from pathlib import Path
from evidence.native_first import recount

def test_matched_block_yields_on_both_panels():
    data = Path(__file__).resolve().parents[1] / "evidence" / "results"
    for panel, methods in {
        "original": {
            "bicubic": (61,7), "guard": (129,27), "linear": (137,30),
            "gauss10": (123,21), "gauss10_sim": (100,19),
        },
        "additional": {
            "bicubic": (145,17), "guard": (242,48), "linear": (280,67),
            "gauss10": (235,49), "gauss10_sim": (216,44), "gauss10_keep": (202,36),
            "preserve": (242,48),
        },
    }.items():
        results = list(recount(data / f"blocks_{panel}.csv"))
        assert len(results) == 2 * len(methods)
        for side, method, total, native, own, added, retained in results:
            assert side in (16,32)
            assert max(native,own)<=retained<=total
            assert native+added==retained==methods[method][side==32]
            assert total == (192 if panel=="original" else 320)*256//(side*side)
