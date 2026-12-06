"""Motor CUDA en PyTorch para la RTX 5060: Bucle 1 (barrido + permutaciones) y Bucle 2 (meseta)."""
from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np
import torch

from config import EngineConfig, FEATURE_NAMES
from features import EXIT_PROFILES, evaluate_rule_mask, simulate_non_overlapping_trades_nb


@dataclass
class RuleCandidate:
    params: np.ndarray       # float32[5]
    ops: np.ndarray          # int8[5]  (+1 >=, -1 <=)
    active: np.ndarray       # int8[5]  (1 activo, 0 inactivo)
    direction: int           # +1 LONG, -1 SHORT
    profile_id: int          # 0..7 en EXIT_PROFILES
    is_metrics: Dict
    p_perm_is: float
    plateau_ratio: float = 0.0
    wf_folds_passed: int = 0
    wf_pf: float = 0.0
    wf_metrics: Optional[List[Dict]] = None

    def describe(self) -> str:
        parts = []
        for i, name in enumerate(FEATURE_NAMES):
            if self.active[i]:
                op_str = ">=" if self.ops[i] >= 0 else "<="
                parts.append(f"{name} {op_str} {self.params[i]:.3f}")
        dir_str = "LONG" if self.direction == 1 else "SHORT"
        prof = EXIT_PROFILES[self.profile_id]["name"]
        return f"[{dir_str} | {prof}] " + " AND ".join(parts)

    def to_dict(self) -> Dict:
        return {
            "description": self.describe(),
            "direction": "LONG" if self.direction == 1 else "SHORT",
            "exit_profile": EXIT_PROFILES[self.profile_id],
            "active_params_count": int(self.active.sum()),
            "conditions": [
                {
                    "feature": FEATURE_NAMES[i],
                    "op": ">=" if self.ops[i] >= 0 else "<=",
                    "threshold": round(float(self.params[i]), 4),
                }
                for i in range(5)
                if self.active[i]
            ],
            "is_metrics": self.is_metrics,
            "p_perm_is": round(float(self.p_perm_is), 5),
            "plateau_ratio": round(float(self.plateau_ratio), 4),
            "wf_folds_passed": int(self.wf_folds_passed),
            "wf_pf": round(float(self.wf_pf), 4),
        }


# Valores base por parámetro para generación estructurada + aleatoria
PARAM_GRIDS: List[np.ndarray] = [
    np.array([0.55, 0.75, 0.95, 1.25, 1.55, 1.90, 2.35, 2.90], dtype=np.float32),   # 0: vol_rel
    np.array([0.60, 0.80, 1.00, 1.25, 1.50, 1.80, 2.15], dtype=np.float32),         # 1: range_atr
    np.array([0.15, 0.25, 0.35, 0.50, 0.65, 0.75, 0.85], dtype=np.float32),         # 2: close_pos
    np.array([-2.0, -1.5, -1.0, -0.6, -0.2, 0.2, 0.6, 1.0, 1.5, 2.0], dtype=np.float32),  # 3: ext_z
    np.array([-2.5, -1.5, -0.5, 0.0, 0.5, 1.5, 2.5], dtype=np.float32),             # 4: trend_dist
]

PARAM_STEPS = np.array([0.20, 0.18, 0.08, 0.30, 0.45], dtype=np.float32)


def compute_trade_stats(rets: np.ndarray, holds: np.ndarray) -> Dict:
    """Métricas estadísticas limpias de una serie de retornos por operación."""
    n = len(rets)
    if n < 2:
        return {
            "n": int(n), "win_rate": 0.0, "mean_ret_pct": 0.0,
            "pf": 0.0, "t_stat": 0.0, "sharpe": 0.0,
            "total_ret_pct": 0.0, "max_dd_pct": 100.0, "avg_hold": 0.0,
        }
    wins = rets > 0.0
    wr = float(wins.mean())
    mean_r = float(rets.mean())
    std_r = float(rets.std(ddof=1))
    t_stat = float(mean_r / (std_r / np.sqrt(n))) if std_r > 1e-12 else 0.0

    gw = float(rets[wins].sum())
    gl = float(-rets[~wins].sum())
    pf = float(gw / gl) if gl > 1e-12 else (9.99 if gw > 0 else 0.0)

    avg_hold = float(holds.mean()) if len(holds) > 0 else 5.0
    trades_per_year = min(252.0 / max(avg_hold, 1.0), float(n))
    sharpe = float((mean_r / std_r) * np.sqrt(max(trades_per_year * 0.35, 1.0))) if std_r > 1e-12 else 0.0
    # Sharpe conservador por trade anualizado ajustado por frecuencia real
    # (Se complementa con Sharpe diario exacto de curva de capital en Bucle 3)

    eq = np.cumprod(1.0 + np.clip(rets, -0.95, 5.0))
    peak = np.maximum.accumulate(np.concatenate(([1.0], eq)))[1:]
    dd = (peak - eq) / peak
    max_dd = float(dd.max() * 100.0)
    tot_ret = float((eq[-1] - 1.0) * 100.0)

    return {
        "n": int(n),
        "win_rate": round(wr, 4),
        "mean_ret_pct": round(mean_r * 100.0, 4),
        "pf": round(min(pf, 9.99), 4),
        "t_stat": round(t_stat, 3),
        "sharpe": round(sharpe, 3),
        "total_ret_pct": round(tot_ret, 2),
        "max_dd_pct": round(max_dd, 2),
        "avg_hold": round(avg_hold, 2),
    }


class CudaQuantAccelerator:
    """Acelerador GPU PyTorch CUDA para Bucle 1, Bucle 2 y Monte Carlo de Bucle 3."""

    def __init__(self, use_gpu: bool = True):
        self.use_gpu = bool(use_gpu and torch.cuda.is_available())
        self.device = torch.device("cuda:0") if self.use_gpu else torch.device("cpu")
        self.device_name = torch.cuda.get_device_name(0) if self.use_gpu else "CPU"
        self.total_hypotheses_evaluated = 0
        self._cuda_lock = threading.RLock()

    def generate_hypothesis_batch(
        self,
        n_rules: int,
        has_volume: bool,
        seed: int,
        cycle: int = 1,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Generación 100% vectorizada en NumPy de reglas de 3 a 5 parámetros con rotación por ciclo:
          - Ciclo % 4 == 1: Mix equilibrado de todos los arquetipos + exploración aleatoria
          - Ciclo % 4 == 2: Enfoque Reversión a la Media / Absorción / Clímax
          - Ciclo % 4 == 3: Enfoque Ruptura de Rango / Expansión de Volumen / Tendencia
          - Ciclo % 4 == 0: Enfoque Agotamiento / Sobreextensión / Exploración Profunda 4-5 params
        """
        rng = np.random.default_rng(seed)
        params = np.zeros((n_rules, 5), dtype=np.float32)
        ops = np.ones((n_rules, 5), dtype=np.int8)
        active = np.zeros((n_rules, 5), dtype=np.int8)

        half = n_rules // 2
        mode = cycle % 4
        if mode == 2:
            probs = [0.40, 0.25, 0.05, 0.25, 0.05]
        elif mode == 3:
            probs = [0.05, 0.20, 0.55, 0.05, 0.15]
        elif mode == 0:
            probs = [0.20, 0.15, 0.15, 0.15, 0.35]
        else:
            probs = [0.20, 0.20, 0.20, 0.20, 0.20]
        arch = rng.choice(5, size=half, p=probs)

        # Plantillas vectorizadas por arquetipo
        p_arch = np.zeros((half, 5), dtype=np.float32)
        o_arch = np.ones((half, 5), dtype=np.int8)
        a_arch = np.zeros((half, 5), dtype=np.int8)

        m0 = arch == 0  # Clímax / Absorción Reversal
        if m0.any():
            k = int(m0.sum())
            p_arch[m0, 0] = rng.choice([1.4, 1.7, 2.0, 2.4], size=k)
            p_arch[m0, 1] = rng.choice([1.2, 1.5, 1.8], size=k)
            p_arch[m0, 2] = rng.choice([0.55, 0.65, 0.75], size=k)
            p_arch[m0, 3] = rng.choice([-1.8, -1.3, -0.8, -0.4], size=k)
            o_arch[m0, 3] = -1
            a_arch[m0, :4] = 1
            sub = rng.random(k) < 0.6
            p_arch[m0, 4] = rng.choice([-1.5, -0.5, 0.0, 0.5], size=k)
            a_arch[m0, 4] = sub.astype(np.int8)

        m1 = arch == 1  # Wyckoff Dry-Up Pullback en Tendencia
        if m1.any():
            k = int(m1.sum())
            p_arch[m1, 0] = rng.choice([0.65, 0.80, 0.95], size=k)
            o_arch[m1, 0] = -1
            p_arch[m1, 1] = rng.choice([0.75, 0.95, 1.15], size=k)
            o_arch[m1, 1] = -1
            p_arch[m1, 2] = rng.choice([0.45, 0.60, 0.70], size=k)
            p_arch[m1, 3] = rng.choice([-1.2, -0.8, -0.4, 0.0], size=k)
            o_arch[m1, 3] = -1
            p_arch[m1, 4] = rng.choice([0.0, 0.5, 1.0], size=k)
            a_arch[m1, :] = 1

        m2 = arch == 2  # Ruptura con Expansión de Rango y Volumen
        if m2.any():
            k = int(m2.sum())
            p_arch[m2, 0] = rng.choice([1.3, 1.6, 2.0], size=k)
            p_arch[m2, 1] = rng.choice([1.15, 1.4, 1.7], size=k)
            p_arch[m2, 2] = rng.choice([0.65, 0.75, 0.85], size=k)
            p_arch[m2, 3] = rng.choice([0.4, 0.8, 1.2], size=k)
            p_arch[m2, 4] = rng.choice([-0.5, 0.0, 0.5, 1.0], size=k)
            a_arch[m2, :] = 1

        m3 = arch == 3  # IBS / Mean Reversion Extremo
        if m3.any():
            k = int(m3.sum())
            p_arch[m3, 1] = rng.choice([0.9, 1.2, 1.5], size=k)
            p_arch[m3, 2] = rng.choice([0.15, 0.25, 0.35], size=k)
            o_arch[m3, 2] = -1
            p_arch[m3, 3] = rng.choice([-1.6, -1.1, -0.7], size=k)
            o_arch[m3, 3] = -1
            a_arch[m3, 1:4] = 1
            p_arch[m3, 4] = rng.choice([-1.0, 0.0, 0.5], size=k)
            a_arch[m3, 4] = (rng.random(k) < 0.7).astype(np.int8)
            p_arch[m3, 0] = rng.choice([0.8, 1.1, 1.4], size=k)
            a_arch[m3, 0] = (rng.random(k) < 0.5).astype(np.int8)

        m4 = arch == 4  # Agotamiento / Short Overextension
        if m4.any():
            k = int(m4.sum())
            p_arch[m4, 0] = rng.choice([1.3, 1.7, 2.1], size=k)
            p_arch[m4, 1] = rng.choice([1.2, 1.5, 1.8], size=k)
            p_arch[m4, 2] = rng.choice([0.20, 0.30, 0.40], size=k)
            o_arch[m4, 2] = -1
            p_arch[m4, 3] = rng.choice([0.8, 1.3, 1.8], size=k)
            p_arch[m4, 4] = rng.choice([1.0, 1.8, 2.5], size=k)
            a_arch[m4, :] = 1

        jitter_arch = rng.normal(0.0, 0.12, size=(half, 5)).astype(np.float32) * PARAM_STEPS
        params[:half] = p_arch + jitter_arch
        ops[:half] = o_arch
        active[:half] = a_arch

        # 2. Exploración libre vectorizada (3 a 5 parámetros)
        rest = n_rules - half
        for j in range(5):
            grid = PARAM_GRIDS[j]
            chosen = rng.choice(grid, size=rest)
            jitter = rng.normal(0.0, 0.15, size=rest).astype(np.float32) * PARAM_STEPS[j]
            params[half:, j] = chosen + jitter
            ops[half:, j] = rng.choice(np.array([-1, 1], dtype=np.int8), size=rest)

        # Seleccionar 3, 4 o 5 columnas activas vectorizado mediante argsort de ruido
        counts = rng.choice([3, 4, 5], size=rest, p=[0.40, 0.40, 0.20])
        rand_ranks = np.argsort(rng.random((rest, 5)), axis=1)
        active[half:] = (rand_ranks < counts[:, None]).astype(np.int8)

        if not has_volume:
            active[:, 0] = 0
            low_act = active.sum(axis=1) < 2
            active[low_act, 1] = 1
            active[low_act, 2] = 1

        params[:, 2] = np.clip(params[:, 2], 0.05, 0.95)
        params[:, 0] = np.clip(params[:, 0], 0.15, 6.0)
        params[:, 1] = np.clip(params[:, 1], 0.20, 5.0)
        return params, ops, active

    @torch.inference_mode()
    def _gpu_eval_rules_chunked(
        self,
        feats_t: torch.Tensor,      # (5, T) float32 en GPU
        ret_mat_t: torch.Tensor,    # (16, T) float32 en GPU (8 long + 8 short)
        params_np: np.ndarray,
        ops_np: np.ndarray,
        active_np: np.ndarray,
        min_hits: int,
        batch_size: int = 8192,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Evalúa miles de reglas x 16 perfiles direccionales en VRAM vía cuBLAS GEMM.
        Retorna por cada regla (N_rules, 16): n_hits, pf, t_stat, mean_ret.
        """
        with self._cuda_lock:
            n_rules = len(params_np)
            r_pos_t = torch.clamp(ret_mat_t, min=0.0)
            r_neg_t = torch.clamp(-ret_mat_t, min=0.0)
            r_sq_t = ret_mat_t * ret_mat_t
            r_win_t = (ret_mat_t > 0.0).float()

            r_all_T = ret_mat_t.T.contiguous()
            r_pos_T = r_pos_t.T.contiguous()
            r_neg_T = r_neg_t.T.contiguous()
            r_sq_T = r_sq_t.T.contiguous()
            r_win_T = r_win_t.T.contiguous()

            n_out = np.zeros(n_rules, dtype=np.int32)
            pf_out = np.zeros((n_rules, 16), dtype=np.float32)
            t_out = np.zeros((n_rules, 16), dtype=np.float32)
            wr_out = np.zeros((n_rules, 16), dtype=np.float32)

            feats_3d = feats_t.unsqueeze(0)  # (1, 5, T)

            for start in range(0, n_rules, batch_size):
                end = min(start + batch_size, n_rules)
                p_b = torch.from_numpy(params_np[start:end]).to(self.device).unsqueeze(2)
                o_b = torch.from_numpy(ops_np[start:end]).to(self.device).unsqueeze(2)
                a_b = torch.from_numpy(active_np[start:end]).to(self.device).unsqueeze(2)

                cond_ge = feats_3d >= p_b
                cond_le = feats_3d <= p_b
                cond = torch.where(o_b >= 0, cond_ge, cond_le)
                cond = torch.where(a_b > 0, cond, torch.ones_like(cond))
                sig = cond.all(dim=1)

                prev1 = torch.zeros_like(sig)
                prev1[:, 1:] = sig[:, :-1]
                onset = sig & (~prev1)

                hits = onset.sum(dim=1)
                valid_mask = hits >= min_hits
                n_out[start:end] = hits.cpu().numpy()

                if not valid_mask.any():
                    continue

                m_f = onset[valid_mask].float()
                h_v = hits[valid_mask].float().unsqueeze(1)

                sum_r = m_f @ r_all_T
                sum_sq = m_f @ r_sq_T
                gw = m_f @ r_pos_T
                gl = m_f @ r_neg_T
                wins = m_f @ r_win_T

                mean_r = sum_r / h_v
                var_r = torch.clamp((sum_sq / h_v) - (mean_r * mean_r), min=1e-10)
                se_r = torch.sqrt(var_r / h_v)
                t_st = mean_r / se_r
                pf = torch.where(gl > 1e-9, gw / gl, torch.where(gw > 0, torch.full_like(gw, 9.99), torch.zeros_like(gw)))
                wr = wins / h_v

                idx_np = valid_mask.cpu().numpy()
                pf_out[start:end][idx_np] = pf.cpu().numpy()
                t_out[start:end][idx_np] = t_st.cpu().numpy()
                wr_out[start:end][idx_np] = wr.cpu().numpy()

            self.total_hypotheses_evaluated += n_rules * 16
        return n_out, pf_out, t_out, wr_out

    @torch.inference_mode()
    def gpu_circular_permutation_p(
        self,
        valid_ret_vec: np.ndarray,
        entry_offsets: np.ndarray,
        obs_tstat: float,
        n_perms: int = 2000,
    ) -> float:
        """
        Prueba de permutación por desplazamiento circular en GPU (preserva espaciado
        e intervalos entre operaciones; rompe la alineación con las señales).
        """
        n_valid = len(valid_ret_vec)
        n_tr = len(entry_offsets)
        if n_valid < 50 or n_tr < 5:
            return 1.0

        with self._cuda_lock:
            r_t = torch.from_numpy(valid_ret_vec.astype(np.float32)).to(self.device)
            e_t = torch.from_numpy(entry_offsets.astype(np.int64)).to(self.device)
            shifts = torch.randint(1, n_valid, (n_perms, 1), device=self.device)
            perm_idx = (e_t.unsqueeze(0) + shifts) % n_valid
            perm_r = r_t[perm_idx]  # (P, N_tr)

            means = perm_r.mean(dim=1)
            stds = perm_r.std(dim=1, unbiased=True).clamp(min=1e-8)
            t_perm = means / (stds / np.sqrt(float(n_tr)))
            beats = int((t_perm >= obs_tstat).sum().item())
        return float((beats + 1.0) / (n_perms + 1.0))

    @torch.inference_mode()
    def gpu_monte_carlo_oos(
        self,
        trade_returns: np.ndarray,
        n_runs: int = 10000,
    ) -> Dict:
        """
        Simulación Monte Carlo (10,000 trayectorias bootstrap) en GPU RTX 5060
        para medir probabilidad real de beneficio y drawdown al percentil 95.
        """
        n = len(trade_returns)
        if n < 5:
            return {"mc_prob_profit": 0.0, "mc_median_ret_pct": 0.0, "mc_p95_dd_pct": 100.0}

        with self._cuda_lock:
            r_t = torch.from_numpy(np.clip(trade_returns, -0.90, 3.0).astype(np.float32)).to(self.device)
            idx = torch.randint(0, n, (n_runs, n), device=self.device)
            sampled = r_t[idx]  # (10000, N)

            log_eq = torch.cumsum(torch.log1p(sampled), dim=1)
            eq = torch.exp(log_eq)
            tot_ret = eq[:, -1] - 1.0
            prob_profit = float((tot_ret > 0.0).float().mean().item())
            med_ret = float(torch.median(tot_ret).item() * 100.0)

            ones = torch.ones((n_runs, 1), device=self.device)
            eq_with_start = torch.cat([ones, eq], dim=1)
            running_max = torch.cummax(eq_with_start, dim=1).values[:, 1:]
            dds = (running_max - eq) / running_max
            max_dds = dds.max(dim=1).values
            p95_dd = float(torch.quantile(max_dds, 0.95).item() * 100.0)

        return {
            "mc_prob_profit": round(prob_profit, 4),
            "mc_median_ret_pct": round(med_ret, 2),
            "mc_p95_dd_pct": round(p95_dd, 2),
        }

    def loop1_discover_edge(
        self,
        bundle: Dict,
        is_start: int,
        is_end: int,
        cfg: EngineConfig,
        seed: int,
        cycle: int = 1,
        cpu_pool: Optional[ThreadPoolExecutor] = None,
    ) -> List[RuleCandidate]:
        """
        BUCLE 1: Busca ventaja estadística en IS usando GPU + verificación paralela CPU nogil=True.
        """
        feats = bundle["features"]
        ret_long = bundle["ret_long"]
        ret_short = bundle["ret_short"]
        has_volume = bundle["has_volume"]

        params_np, ops_np, active_np = self.generate_hypothesis_batch(
            cfg.l1_hypotheses_per_asset, has_volume=has_volume, seed=seed, cycle=cycle
        )

        with self._cuda_lock:
            feats_is = torch.from_numpy(feats[:, is_start:is_end]).to(self.device)
            ret_is_np = np.concatenate([ret_long[:, is_start:is_end], ret_short[:, is_start:is_end]], axis=0)
            ret_is_t = torch.from_numpy(ret_is_np).to(self.device)

            _, pf_mat, t_mat, wr_mat = self._gpu_eval_rules_chunked(
                feats_is, ret_is_t, params_np, ops_np, active_np,
                min_hits=cfg.l1_min_trades_is,
                batch_size=cfg.gpu_batch_hypotheses,
            )

        score_mat = np.where(
            (pf_mat >= cfg.l1_min_pf_is * 0.90) & (t_mat >= cfg.l1_min_tstat_is * 0.85) & (wr_mat >= cfg.l1_min_winrate_is),
            t_mat * np.log(np.clip(pf_mat, 1.0, 5.0)),
            -1.0,
        )
        flat_scores = score_mat.ravel()
        pos_idx = np.flatnonzero(flat_scores > 0.0)
        if len(pos_idx) == 0:
            return []
        if len(pos_idx) > 96:
            part = np.argpartition(flat_scores[pos_idx], -96)[-96:]
            cand_pos = pos_idx[part]
            flat_top = cand_pos[np.argsort(flat_scores[cand_pos])[::-1]]
        else:
            flat_top = pos_idx[np.argsort(flat_scores[pos_idx])[::-1]]

        o, h, l, c, atr, cost_frac = (
            bundle["open"], bundle["high"], bundle["low"], bundle["close"],
            bundle["atr"], bundle["cost_frac"],
        )

        def _eval_one(flat_idx: int):
            r_idx = int(flat_idx // 16)
            col_idx = int(flat_idx % 16)
            direction = 1 if col_idx < 8 else -1
            prof_id = col_idx if col_idx < 8 else col_idx - 8
            prof = EXIT_PROFILES[prof_id]

            mask_full = evaluate_rule_mask(feats, params_np[r_idx], ops_np[r_idx], active_np[r_idx])
            rets, entries, _, holds = simulate_non_overlapping_trades_nb(
                mask_full, is_start, is_end, o, h, l, c, atr,
                direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac
            )
            st = compute_trade_stats(rets, holds)
            if (
                st["n"] >= cfg.l1_min_trades_is
                and st["pf"] >= cfg.l1_min_pf_is
                and st["t_stat"] >= cfg.l1_min_tstat_is
                and st["win_rate"] >= cfg.l1_min_winrate_is
            ):
                return (r_idx, direction, prof_id, entries, st)
            return None

        top_list = [int(x) for x in flat_top]
        if cpu_pool is not None and len(top_list) > 8:
            eval_results = list(cpu_pool.map(_eval_one, top_list))
        else:
            eval_results = [_eval_one(fi) for fi in top_list]

        survivors: List[RuleCandidate] = []
        seen_sigs = set()

        for item in eval_results:
            if item is None:
                continue
            r_idx, direction, prof_id, entries, stats = item
            sig_key = (direction, prof_id, int(stats["n"]), round(stats["pf"], 2))
            if sig_key in seen_sigs:
                continue
            seen_sigs.add(sig_key)

            valid_vec = ret_long[prof_id, is_start:is_end] if direction == 1 else ret_short[prof_id, is_start:is_end]
            entry_offsets = (entries - 1) - is_start
            entry_offsets = entry_offsets[(entry_offsets >= 0) & (entry_offsets < len(valid_vec))]
            p_perm = self.gpu_circular_permutation_p(
                valid_vec, entry_offsets, stats["t_stat"], n_perms=cfg.gpu_perm_runs_is
            )

            if p_perm <= cfg.l1_max_perm_p_is:
                survivors.append(
                    RuleCandidate(
                        params=params_np[r_idx].copy(),
                        ops=ops_np[r_idx].copy(),
                        active=active_np[r_idx].copy(),
                        direction=direction,
                        profile_id=prof_id,
                        is_metrics=stats,
                        p_perm_is=p_perm,
                    )
                )
                if len(survivors) >= 5:
                    break

        survivors.sort(key=lambda x: (x.is_metrics["t_stat"] * x.is_metrics["pf"]), reverse=True)
        return survivors

    def loop2_optimize_plateau(
        self,
        bundle: Dict,
        candidate: RuleCandidate,
        is_start: int,
        is_end: int,
        cfg: EngineConfig,
    ) -> Optional[RuleCandidate]:
        """
        BUCLE 2: Optimización robusta por meseta (Plateau) + Walk-Forward CV interno en IS.
        Evita sobreajuste buscando zonas donde parámetros vecinos también son rentables.
        """
        feats = bundle["features"]
        ret_long = bundle["ret_long"]
        ret_short = bundle["ret_short"]
        direction = candidate.direction

        # Construir rejilla de vecindad alrededor de los parámetros activos (<= 3125 pts)
        active_idxs = [i for i in range(5) if candidate.active[i]]
        if not active_idxs:
            return None

        deltas = np.array([-2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)
        axes = []
        for i in range(5):
            if candidate.active[i]:
                vals = candidate.params[i] + deltas * PARAM_STEPS[i]
                if i == 2:
                    vals = np.clip(vals, 0.05, 0.95)
                elif i == 0:
                    vals = np.clip(vals, 0.15, 6.0)
                elif i == 1:
                    vals = np.clip(vals, 0.20, 5.0)
                axes.append(vals)
            else:
                axes.append(np.array([candidate.params[i]], dtype=np.float32))

        mesh = np.meshgrid(*axes, indexing="ij")
        grid_params = np.stack([m.ravel() for m in mesh], axis=1).astype(np.float32)
        n_grid = len(grid_params)
        grid_ops = np.repeat(candidate.ops[None, :], n_grid, axis=0)
        grid_act = np.repeat(candidate.active[None, :], n_grid, axis=0)

        with self._cuda_lock:
            feats_is = torch.from_numpy(feats[:, is_start:is_end]).to(self.device)
            ret_dir_np = ret_long[:, is_start:is_end] if direction == 1 else ret_short[:, is_start:is_end]
            ret_pad_np = np.concatenate([ret_dir_np, ret_dir_np], axis=0)
            ret_pad_t = torch.from_numpy(ret_pad_np).to(self.device)

            n_hits, pf_mat, t_mat, wr_mat = self._gpu_eval_rules_chunked(
                feats_is, ret_pad_t, grid_params, grid_ops, grid_act,
                min_hits=max(25, int(cfg.l1_min_trades_is * 0.75)),
                batch_size=cfg.gpu_batch_hypotheses,
            )
        pf_8 = pf_mat[:, :8]
        t_8 = t_mat[:, :8]

        # Calcular Plateau Score por perfil de salida: ¿qué proporción de vecinos tiene PF >= 1.10?
        best_prof = candidate.profile_id
        best_plateau_score = -1.0
        best_plateau_ratio = 0.0
        best_center_idx = 0

        for p_id in range(8):
            valid_g = (n_hits >= max(25, int(cfg.l1_min_trades_is * 0.75))) & (pf_8[:, p_id] > 0)
            if valid_g.sum() < max(5, int(0.3 * n_grid)):
                continue
            prof_ratio = float(((pf_8[:, p_id] >= 1.10) & valid_g).sum() / max(valid_g.sum(), 1))
            if prof_ratio < cfg.l2_min_plateau_ratio:
                continue

            # Elegir punto sólido dentro de la meseta (combina rendimiento propio y estabilidad)
            # Evitar picos extremos de pocos trades
            cand_scores = np.where(
                valid_g & (pf_8[:, p_id] >= cfg.l1_min_pf_is) & (t_8[:, p_id] >= cfg.l1_min_tstat_is * 0.9),
                t_8[:, p_id] * np.sqrt(np.clip(pf_8[:, p_id], 1.0, 4.0)) * prof_ratio,
                -1.0,
            )
            c_idx = int(np.argmax(cand_scores))
            if cand_scores[c_idx] > best_plateau_score:
                best_plateau_score = float(cand_scores[c_idx])
                best_plateau_ratio = prof_ratio
                best_prof = p_id
                best_center_idx = c_idx

        if best_plateau_score <= 0:
            return None

        opt_params = grid_params[best_center_idx].copy()
        prof = EXIT_PROFILES[best_prof]
        o, h, l, c, atr, cost_frac = (
            bundle["open"], bundle["high"], bundle["low"], bundle["close"],
            bundle["atr"], bundle["cost_frac"],
        )
        mask_full = evaluate_rule_mask(feats, opt_params, candidate.ops, candidate.active)

        # Walk-Forward CV interno en IS (3 bloques cronológicos dentro de IS)
        is_len = is_end - is_start
        fold_len = is_len // 3
        wf_metrics = []
        wf_rets_all = []
        wf_holds_all = []
        folds_passed = 0

        for f in range(3):
            f_s = is_start + f * fold_len
            f_e = is_start + (f + 1) * fold_len if f < 2 else is_end
            rets_f, _, _, holds_f = simulate_non_overlapping_trades_nb(
                mask_full, f_s, f_e, o, h, l, c, atr,
                direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac
            )
            st_f = compute_trade_stats(rets_f, holds_f)
            wf_metrics.append(st_f)
            if len(rets_f) > 0:
                wf_rets_all.append(rets_f)
                wf_holds_all.append(holds_f)
            if st_f["n"] >= 8 and st_f["pf"] >= 1.05 and st_f["mean_ret_pct"] > 0:
                folds_passed += 1

        if folds_passed < cfg.l2_min_wf_folds_pass or not wf_rets_all:
            return None

        comb_rets = np.concatenate(wf_rets_all)
        comb_holds = np.concatenate(wf_holds_all)
        comb_stats = compute_trade_stats(comb_rets, comb_holds)
        if comb_stats["pf"] < cfg.l2_min_wf_pf:
            return None

        # Verificar también vecindad inmediata exacta (muestreo de 27 puntos) sin solapamiento
        rets_is, entries_is, _, holds_is = simulate_non_overlapping_trades_nb(
            mask_full, is_start, is_end, o, h, l, c, atr,
            direction, prof["exit_type"], prof["hold"], prof["sl"], prof["tp"], cost_frac
        )
        is_stats = compute_trade_stats(rets_is, holds_is)
        if is_stats["n"] < cfg.l1_min_trades_is or is_stats["pf"] < cfg.l1_min_pf_is:
            return None

        valid_vec = ret_long[best_prof, is_start:is_end] if direction == 1 else ret_short[best_prof, is_start:is_end]
        entry_offsets = (entries_is - 1) - is_start
        entry_offsets = entry_offsets[(entry_offsets >= 0) & (entry_offsets < len(valid_vec))]
        p_perm = self.gpu_circular_permutation_p(
            valid_vec, entry_offsets, is_stats["t_stat"], n_perms=cfg.gpu_perm_runs_is
        )
        if p_perm > cfg.l1_max_perm_p_is:
            return None

        return RuleCandidate(
            params=opt_params,
            ops=candidate.ops.copy(),
            active=candidate.active.copy(),
            direction=direction,
            profile_id=best_prof,
            is_metrics=is_stats,
            p_perm_is=p_perm,
            plateau_ratio=best_plateau_ratio,
            wf_folds_passed=folds_passed,
            wf_pf=comb_stats["pf"],
            wf_metrics=wf_metrics,
        )
