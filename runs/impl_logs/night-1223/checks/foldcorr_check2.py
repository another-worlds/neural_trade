"""Is the neighbours' correlation of the kind the common training minutes would give? 365-day windows share 97/94% at distances 1/2 and 77-92% at 3-8; short windows 50-66/1-31% and 0."""
import io, sys, contextlib
with contextlib.redirect_stdout(io.StringIO()):
    exec(open("foldcorr_check.py", encoding="utf-8").read())
near = lambda v: prod(v, 1)
for k, v in pairs.items():
    a, b = mbb(near(v)), mbb(far(v))
    print(f"{k:22} distance 1 {a[0]:+.2f} [{a[1]:+.2f}, {a[2]:+.2f}]   distances 3-8 {b[0]:+.2f} [{b[1]:+.2f}, {b[2]:+.2f}]")
L = ("dir ind-ret 365d", "size all-har 365d"); S = ("dir ind-ret 30d", "size all-har 20.8d")
d1 = 0.5 * sum(near(pairs[a]) - near(pairs[b]) for a, b in zip(L, S))
print("distance 1, 365-day (97%% common) minus short (50-66%% common): %+.3f [%+.3f, %+.3f]" % mbb(d1))
drop = 0.5 * sum(near(pairs[a])[:253] - far(pairs[a]) for a in L)
print("365-day windows, distance 1 (97%%) minus distances 3-8 (77-92%%): %+.3f [%+.3f, %+.3f]" % mbb(drop))
drop = 0.5 * sum(near(pairs[a])[:253] - far(pairs[a]) for a in S)
print("short windows, distance 1 (50-66%%) minus distances 3-8 (0%%): %+.3f [%+.3f, %+.3f]" % mbb(drop))
