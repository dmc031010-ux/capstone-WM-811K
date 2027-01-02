"""Checks for scripts/run_lot_recurrence.py. Run: python tests/test_lot_recurrence.py [words in the test name] (CPU, small random maps)."""
import json
import os
import sys
import tempfile
from unittest import mock

import numpy as np
import torch

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [REPO, os.path.join(REPO, "scripts")]

import run_lot_recurrence as R
from wafer.data import pack2bit


def random_maps(n, seed=0, fail=0.3):
    """Round wafers with random failures, values {0: outside, 1: pass, 2: fail}."""
    g = np.random.default_rng(seed)
    yy, xx = np.mgrid[:96, :96] - 47.5
    disc = yy ** 2 + xx ** 2 < 46 ** 2
    coarse = g.random((n, 24, 24)) < fail
    return (disc * (1 + coarse.repeat(4, 1).repeat(4, 2))).astype(np.uint8)


def make_lots(maps, L, product):
    return R.Lots(torch.from_numpy(pack2bit(maps)), np.asarray(L), np.asarray(product), np.full(len(maps), 700))


def test_same_size_or_a_shared_lot_is_one_product_group():
    # lots 0-1: same size, other die count; lot 2 mixes two sizes; lot 3 has only the second size; lot 4 is unrelated
    lot = np.array([0, 1, 2, 2, 3, 4])
    shape = np.array([[30, 30, 700], [30, 30, 712], [30, 30, 700], [31, 30, 720], [31, 30, 720], [50, 50, 1900]])
    g = R.product_groups(lot, shape)
    assert len(set(g[:5])) == 1
    assert g[5] != g[0]


def test_small_lots_and_rare_products_are_left_out():
    # product 0: six lots of 10 wafers and one of 9; product 1: five lots of 10 wafers
    lot = np.r_[np.repeat(np.arange(6), 10), np.repeat(6, 9), np.repeat(np.arange(7, 12), 10)]
    product = np.r_[np.zeros(69, int), np.ones(50, int)]
    keep = np.ones(119, bool)
    rows, L = R.usable(lot, product, keep)
    assert rows.tolist() == list(range(60))
    assert np.bincount(L).tolist() == [10] * 6
    keep[0] = False  # one lot falls to 9 wafers, so product 0 is left with five lots
    assert len(R.usable(lot, product, keep)[0]) == 0


def test_a_wafer_recorded_twice_in_a_lot_is_found():
    maps = random_maps(20)
    maps[7] = maps[3]
    maps[7, 40:44, 40:44] = 3 - maps[7, 40:44, 40:44]  # one die differs
    maps[12] = maps[0]                                 # same map in ANOTHER lot is not a copy inside the lot
    found = R.copies(torch.from_numpy(pack2bit(maps)), np.repeat([0, 1], 10))
    assert np.nonzero(found)[0].tolist() == [3, 7]


def test_correlation_uses_only_cells_on_the_wafer():
    w = torch.tensor([[1.0, 1, 1, 0]])
    r = R.masked_corr(torch.tensor([[1.0, 2, 3, 100]]), torch.tensor([[2.0, 4, 6, -50]]), w)
    assert abs(r.item() - 1) < 1e-5
    flat = torch.zeros(1, 4, requires_grad=True)       # a constant map has no pattern: 0, and a finite gradient
    r = R.masked_corr(flat, torch.tensor([[2.0, 4, 6, 0]]), w)
    r.sum().backward()
    assert r.item() == 0 and torch.isfinite(flat.grad).all()


def test_siblings_are_three_other_wafers_of_the_same_lot():
    sizes = [4, 10, 25]
    L = np.repeat(np.arange(3), sizes)
    lots = make_lots(random_maps(39), L, [0, 0, 0])
    rows = torch.arange(39)
    g = torch.Generator().manual_seed(0)
    met = np.zeros((39, 39), bool)
    for _ in range(300):
        s = lots.siblings(rows, R.draw_offsets(lots.n[lots.L[rows]], g))
        assert s.shape == (39, 3)
        assert (lots.L[s] == lots.L[rows][:, None]).all()
        assert (s != rows[:, None]).all()
        assert (s[:, 0] != s[:, 1]).all() and (s[:, 0] != s[:, 2]).all() and (s[:, 1] != s[:, 2]).all()
        met[rows[:, None], s] = True
    assert met.sum(1).tolist() == [3] * 4 + [9] * 10 + [24] * 25  # every other wafer gets its turn


def truth(maps, L, product, row, sib):
    shown, y, b = make_lots(maps, L, product).look(torch.tensor([row]), torch.tensor([sib]))
    return y.item()


def test_truth_does_not_depend_on_wafers_that_were_shown():
    L, product = np.repeat(np.arange(3), 12), [0, 0, 0]
    maps, other = random_maps(36), random_maps(36, seed=1)
    before = truth(maps, L, product, 3, [4, 5, 6])
    shown = maps.copy()
    shown[[4, 5, 6]] = other[[4, 5, 6]]
    assert abs(truth(shown, L, product, 3, [4, 5, 6]) - before) < 1e-5
    hidden = maps.copy()
    hidden[8] = other[8]
    assert abs(truth(hidden, L, product, 3, [4, 5, 6]) - before) > 1e-3


STRIPE = np.zeros((96, 96), bool)
STRIPE[40:52, 20:76] = True


def test_truth_is_high_only_when_the_hidden_siblings_share_the_pattern():
    L, product = np.repeat(np.arange(3), 12), [0, 0, 0]
    maps = random_maps(36, fail=0.05)
    maps[:12][:, STRIPE] = 2                          # the whole of lot 0 fails in the same stripe
    maps[12:16][:, STRIPE] = 2                        # lot 1: only the four wafers that will be shown do
    # by hand, lot 0: siblings fail .79 more than usual in the stripe, and most of the pattern weight lies there
    assert truth(maps, L, product, 0, [1, 2, 3]) > 0.3
    assert truth(maps, L, product, 12, [13, 14, 15]) < R.TH


def test_a_shared_lack_of_the_usual_pattern_is_not_a_repeat():
    # the product normally fails in the stripe; lot 0 does not, on any of its wafers
    L, product = np.repeat(np.arange(6), 12), [0] * 6
    maps = random_maps(72, fail=0.05)
    maps[12:][:, STRIPE] = 2
    assert max(truth(maps, L, product, i, [i + 1, i + 2, i + 3]) for i in range(8)) < R.TH


def test_a_lot_that_fails_more_everywhere_is_not_a_repeat():
    L, product = np.repeat(np.arange(6), 12), [0] * 6
    maps = np.concatenate([random_maps(12, seed=1, fail=0.5), random_maps(60, seed=2, fail=0.05)])
    assert max(truth(maps, L, product, i, [i + 1, i + 2, i + 3]) for i in range(8)) < R.TH


def test_the_usual_map_of_a_lot_leaves_that_lot_out():
    L, product = np.repeat(np.arange(3), 10), [0, 0, 0]
    maps = random_maps(30)
    a = make_lots(maps, L, product).base
    maps[2] = random_maps(1, seed=5)[0]
    b = make_lots(maps, L, product).base
    assert torch.allclose(a[0], b[0], atol=1e-6)      # its own lot changed: no effect
    assert not torch.allclose(a[1], b[1], atol=1e-4)  # another lot of the same product does see it


def test_usual_map_uses_only_lots_of_the_same_product():
    L = np.repeat(np.arange(4), 10)
    maps = random_maps(40)
    a = make_lots(maps, L, [0, 0, 1, 1]).base
    maps[25] = random_maps(1, seed=5)[0]
    b = make_lots(maps, L, [0, 0, 1, 1]).base
    assert torch.allclose(a[:2], b[:2], atol=1e-6)
    assert not torch.allclose(a[3], b[3], atol=1e-4)


def test_both_wafers_turn_together():
    x = torch.from_numpy(random_maps(8)).float().unsqueeze(1)
    a, b = R.turn(x, x.clone())
    assert torch.equal(a, b)
    assert not torch.equal(a, x)


def test_first_answer_does_not_see_the_second_wafer():
    lots = make_lots(random_maps(36), np.repeat(np.arange(3), 12), [0, 0, 0])
    torch.manual_seed(0)
    net = R.RepeatNet().eval()
    rows = torch.tensor([0, 13, 26])
    p, q = (lots.look(rows, torch.tensor(s))[0] for s in ([[1, 2, 3], [14, 15, 16], [27, 28, 29]], [[5, 6, 7], [18, 19, 20], [31, 32, 33]]))
    with torch.no_grad():
        a, b = net(*p), net(*q)
    assert torch.allclose(a[0], b[0], atol=1e-5)
    assert (a[1] - b[1]).abs().max() > 1e-4


def test_each_answer_trains_the_shared_encoder():
    lots = make_lots(random_maps(36), np.repeat(np.arange(3), 12), [0, 0, 0])
    rows = torch.arange(8)
    shown, y, b = lots.look(rows, lots.siblings(rows, torch.tensor([[1, 2, 3]])))
    for k in (0, 1):
        net = R.RepeatNet()
        out = net(*shown)[k]
        torch.nn.functional.binary_cross_entropy_with_logits(out, torch.tensor([0.0, 1] * 4)).backward()
        g = net.enc.body.s1_c1.weight.grad
        assert torch.isfinite(g).all() and g.abs().sum() > 0


def test_every_level_is_its_own_yes_or_no_question():
    assert R.over(torch.tensor([0.05, 0.10, 0.2, 0.5]), (0.02, 0.10, 0.30)).tolist() == [[1, 0, 0], [1, 0, 0], [1, 1, 0], [1, 1, 1]]


def test_with_several_levels_the_registered_one_is_answered():
    lots = make_lots(random_maps(36), np.repeat(np.arange(3), 12), [0, 0, 0])
    rows = torch.arange(8)
    shown, _, _ = lots.look(rows, lots.siblings(rows, torch.tensor([[1, 2, 3]])))
    net = R.RepeatNet(levels=(0.02, R.TH, 0.30)).eval()
    with torch.no_grad():
        every = net.answers(net.read(*shown))
        for a, b in zip(net(*shown), every):
            assert b.shape == (8, 3) and torch.equal(a, b[:, 1])
        s = R.score(net, lots, rows)
    assert np.allclose(s["D"], every[1][:, 1].numpy(), atol=1e-5) and np.allclose(s["D1"], every[0][:, 1].numpy(), atol=1e-5)


def striped_lots(n_lots, size=12, seed=0, fail=0.01):
    """One kind of lot fails in a stripe on every wafer, one kind on every third wafer, one kind never."""
    maps = random_maps(n_lots * size, seed, fail)
    L = np.repeat(np.arange(n_lots), size)
    hit = (L % 3 == 0) | ((L % 3 == 1) & (np.arange(len(L)) % 3 == 0))
    maps[hit] = np.where(STRIPE, 2, maps[hit])
    return maps, L, np.nonzero(hit)[0]


def auc(score, t):
    return (score[t][:, None] > score[~t][None]).mean()


def test_training_learns_from_the_second_wafer_and_one_map_stays_blind():
    maps, L, hit = striped_lots(36)
    lots = make_lots(maps, L, np.zeros(36, int))
    seen, new = (torch.from_numpy(hit[m]) for m in (L[hit] < 18, L[hit] >= 18))
    for levels in ((R.TH,), (0.05, R.TH, 0.30)):
        net = R.train(lots, seen, R.RepeatNet().enc.state_dict(), seed=0, epochs=5, lr=3e-3, bs=24, levels=levels)
        s = R.score(net, lots, new)
        t = s["y"] > R.TH
        assert t.tolist() == (L[new] % 3 == 0).tolist()  # exactly the lots where every wafer has the stripe
        assert auc(s["D"], t) > 0.9
        assert 0.25 < auc(s["D1"], t) < 0.75             # the striped wafers look alike, so one map must not know


def test_scores_use_the_next_three_wafers_of_the_lot():
    maps, L, hit = striped_lots(4)
    lots = make_lots(maps, L, np.zeros(4, int))
    rows = torch.tensor([11, 12])                      # last wafer of lot 0 goes round to 0, 1, 2; first of lot 1 takes 13, 14, 15
    s = R.score(R.RepeatNet(), lots, rows)
    want = [lots.look(torch.tensor([a]), torch.tensor([b]))[1:] for a, b in ((11, [0, 1, 2]), (12, [13, 14, 15]))]
    assert np.allclose(s["y"], [w[0].item() for w in want], atol=1e-5)
    assert np.allclose(s["B"], [w[1].item() for w in want], atol=1e-5)


def test_gate_needs_both_registered_conditions():
    # columns: three product folds
    ok = dict(B=[.93, .94, .92], C=[.91, .92, .90], D=[.935, .940, .918])
    assert R.gate(ok)
    assert not R.gate(dict(ok, D=[.945, .945, .912]))  # one fold more than .005 below B
    assert not R.gate(dict(ok, D=[.930, .939, .919]))  # average below B
    assert not R.gate(dict(ok, C=[.91, .941, .90]))    # not above C in every fold


def test_a_tag_cannot_be_reused_with_other_settings():
    with tempfile.TemporaryDirectory() as d:
        R.claim(os.path.join(d, "t1"), dict(epochs=10, lr=1.5e-3))
        R.claim(os.path.join(d, "t1"), dict(epochs=10, lr=1.5e-3))   # same settings: resume
        try:
            R.claim(os.path.join(d, "t1"), dict(epochs=20, lr=1.5e-3))
        except SystemExit:
            return
        raise AssertionError("old weights would have been reused silently")


def test_dev_and_final_never_score_the_same_wafer():
    group = np.repeat(np.arange(9), 20)
    defect = np.arange(180) % 2 == 0
    seen = np.arange(180) % 20 < 6
    scored = {"dev": [], "final": []}
    for stage in scored:
        for train_rows, test_rows in R.folds(defect, group, seen, stage):
            assert not set(group[train_rows]) & set(group[test_rows])
            assert defect[train_rows].all() and defect[test_rows].all()
            scored[stage] += test_rows.tolist()
    assert sorted(scored["dev"]) == np.nonzero(defect & seen)[0].tolist()
    assert sorted(scored["final"]) == np.nonzero(defect & ~seen)[0].tolist()


def test_the_whole_run_on_a_tiny_dataset():
    # three products with nine lots of 12 wafers each; enough random failures that no two striped wafers count as copies
    maps, lot, _ = striped_lots(27, fail=0.05)
    size = np.array([[30, 30, 700], [40, 40, 1200], [50, 50, 1900]])[lot // 9]
    init = R.RepeatNet().enc.state_dict()
    init["fc.weight"].zero_()
    init["fc.bias"][:] = torch.eye(9)[0]               # calls every wafer class 0, so all of them are scored
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:  # Windows: a mapped file would hide the real error
        f = lambda name: os.path.join(d, name)
        np.save(f("wm811k_96_packed.npy"), pack2bit(maps))
        np.save(f("wm811k_shapes_dies.npy"), size)
        np.save(f("fail_ratio.npy"), np.full(len(lot), 0.1, np.float32))
        np.save(f("lot.npy"), lot)
        torch.save(init, f("init.pt"))
        args = ["x", "--cache", d, "--records", d, "--lots", f("lot.npy"), "--init", f("init.pt"), "--out", f("out"), "--epochs", "1", "--bs", "48"]
        with mock.patch.multiple(R, LOTS=27, LOOKED=13):
            for stage in ("dev", "final"):
                with mock.patch.object(sys, "argv", args + ["--stage", stage]):
                    R.main()
            stamp = os.path.getmtime(f("out/t1/net_f0_s0.pt"))
            with mock.patch.object(sys, "argv", args + ["--stage", "final", "--seeds", "0", "1"]):
                R.main()                               # seed 0 is reused, seed 1 is added
        assert os.path.getmtime(f("out/t1/net_f0_s0.pt")) == stamp and os.path.exists(f("out/t1/net_f2_s1.pt"))
        with open(f("out/t1/final.json"), encoding="utf-8") as fh:
            final = json.load(fh)
        assert np.shape(final["auc"]["D"]) == (3, 2) and np.shape(final["auc"]["B"]) == (3,)
        assert all(b > 0.9 for b in final["auc"]["B"])  # three more wafers settle it in this toy world
        rows = []
        for stage in ("dev", "final"):
            with np.load(f(f"out/t1/scores_{stage}.npz")) as w:
                rows += w["rows"].tolist()
        assert sorted(rows) == list(range(324))


if __name__ == "__main__":
    bad = 0
    for name, f in list(globals().items()):
        if name.startswith("test_") and all(w in name for w in sys.argv[1:]):
            try:
                f()
                print("ok  ", name)
            except Exception as e:
                bad += 1
                print("FAIL", name, "->", type(e).__name__, str(e)[:160])
    sys.exit(bad > 0)
