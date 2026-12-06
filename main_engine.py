"""Entrypoint CLI ligero (no importa PyTorch en el módulo raíz para evitar carga en workers)."""
from __future__ import annotations

import argparse
import traceback


def main() -> None:
    parser = argparse.ArgumentParser(description="Motor Cuantitativo Infinito 3 Bucles (GPU + 32 Hilos)")
    parser.add_argument("--max-cycles", type=int, default=None, help="Número máximo de ciclos (None = infinito)")
    parser.add_argument("--max-assets", type=int, default=None, help="Límite de activos por ciclo para pruebas rápidas")
    parser.add_argument("--no-dashboard", action="store_true", help="Desactiva el servidor web de telemetría")
    parser.add_argument("--universe", choices=["all", "macro"], default="all", help="Universo de activos")
    parser.add_argument("--profile", choices=["default", "macro"], default="default", help="Perfil de umbrales estadísticos")
    args = parser.parse_args()

    from engine_runner import run_engine

    try:
        run_engine(
            max_cycles=args.max_cycles,
            max_assets_per_cycle=args.max_assets,
            no_dashboard=args.no_dashboard,
            universe=args.universe,
            profile=args.profile,
        )
    except KeyboardInterrupt:
        print("\nInterrumpido por el usuario.", flush=True)
    except Exception:
        traceback.print_exc()


if __name__ == "__main__":
    main()
