"""계산 작업을 따로 뜬 프로세스에서 돌립니다 (취소할 수 있게).  python -m hettda.worker in.pkl out.pkl progress.txt"""
import pickle
import sys
import traceback


def main(inp, outp, prog):
    with open(inp, "rb") as f:
        job = pickle.load(f)
    try:
        from . import pipeline, significance
        if job["task"] == "ph":
            prep = pipeline.prepare(job["raw"], job["params"])
            res = pipeline.run_ph(prep)
            out = {"ok": True, "prep": prep, "res": res}
        elif job["task"] == "sig":
            def progress(t, B):
                with open(prog, "w") as g:
                    g.write(f"{t} {B}")
            band = significance.bootstrap_band(job["prep"], job["res"], B=job["B"], alpha=job["alpha"], seed=job.get("seed", 0),
                                               progress=progress)
            out = {"ok": True, "band": band}
        elif job["task"] == "structure":
            from . import structure
            out = {"ok": True, "tool": job["tool"], "result": structure.run(job["res"], job["tool"], job.get("opts"))}
        else:
            out = {"ok": False, "error": "unknown task"}
    except MemoryError:
        out = {"ok": False, "error": "메모리가 부족합니다. 스케일 상한을 낮추거나 표본을 줄여 보세요."}
    except ImportError as e:
        out = {"ok": False, "error": f"필요한 모듈을 불러오지 못했습니다: {e}"}
    except Exception as e:  # noqa: BLE001
        out = {"ok": False, "error": str(e) or e.__class__.__name__, "trace": traceback.format_exc()}
    with open(outp + ".tmp", "wb") as f:
        pickle.dump(out, f, protocol=4)
    import os
    os.replace(outp + ".tmp", outp)


if __name__ == "__main__":
    main(*sys.argv[1:4])
