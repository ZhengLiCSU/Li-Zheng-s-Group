"""One isolated OriginPro instance, one new project per figure, full numerical readback."""

from plot_origin import Project, project, figure, Path
import sys, traceback, gc


def main():
    dest = Path(sys.argv[1]).resolve()
    failures = []
    with project() as op:
        for number in sys.argv[2:]:
            model = figure(int(number) if number.isdigit() else number)
            out = dest / model.name
            if not (out / "figure_python.pdf").is_file():
                raise ValueError("Render with --engine python first.")
            if (out / "origin.json").exists() or (out / "figure_origin.opju").exists():
                raise FileExistsError(out)
            try:
                print("Starting", model.name, flush=True)
                op.new(asksave=False)
                Project(op, model, out).run()
            except Exception:
                traceback.print_exc()
                failures.append(number)
            finally:
                del model
                gc.collect()
                op.new(asksave=False)
    if failures:
        raise RuntimeError("Check the log for figures " + str(failures))


if __name__ == "__main__":
    main()
