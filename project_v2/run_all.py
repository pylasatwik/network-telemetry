import sys
import time
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=None, help="Override random seed")
    args = parser.parse_args()

    if args.seed is not None:
        import yaml
        cfg_path = ROOT / "config.yaml"
        cfg = yaml.safe_load(cfg_path.read_text())
        cfg["seed"] = args.seed
        cfg_path.write_text(yaml.dump(cfg, default_flow_style=False))
        print(f"Seed set to {args.seed}")

    t0 = time.time()

    print("\n[1/4] Generating data...")
    from code.generate import main as gen
    gen(seed=args.seed)

    print("\n[2/4] Running detection...")
    from code.detect import main as detect
    detect()

    print("\n[3/4] Evaluating...")
    from code.evaluate import main as evaluate
    summary = evaluate()

    print("\n[4/4] Plotting...")
    from code.plot import main as plot
    plot()

    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
