import numpy as np
from reader_flags import (
    warnings_for_stack,
    report,
    INVALID,
    ORPHAN,
    GUARDED17,
    GUARDED28,
    ORIGINAL28,
)


def test_signed_crossing():
    def field(k):
        d = np.zeros_like(p)
        d[:, 0, 0] = k
        d[:, 1, 0] = -k
        d[:, :, 2] = np.sqrt(1 - k * k)
        return d

    p = np.zeros((2, 2, 3), dtype="f")
    p[:, 1, 0] = 1
    p[1, :, 1] = 1
    valid = np.ones((2, 2), bool)
    # Collapse occurs at positive t=10 before and t=8 after.
    first, altered = field(0.05), field(0.0625)
    for reverse in (False, True):
        code = warnings_for_stack(p, first, altered, valid, reverse=reverse)
        assert (code == (ORIGINAL28 | GUARDED28 | (0 if reverse else GUARDED17))).all()
        assert report(code)["new_17"] == (0 if reverse else 4)
        assert report(code)["new_28"] == 0
        code = warnings_for_stack(
            p, field(-0.05), field(-0.0625), valid, reverse=reverse
        )
        assert report(code)["new_17"] == (4 if reverse else 0)
    valid[0] = False
    code = warnings_for_stack(p, first, altered, valid, reverse=True)
    assert (code[0] == INVALID).all() and (code[1] == ORPHAN).all()


if __name__ == "__main__":
    test_signed_crossing()
    print("Subrange, sign, invalid and orphan tests passed")
