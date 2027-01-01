# Distance KDE for mesoscopic polarization

The production solver supports direct evaluation and a linearly binned FFT estimator. The model request builders use eight subdivisions per output interval for an explicitly selected distance KDE. The public solver uses a direct mixture when the subdivision count is zero or omitted. The [observation contract](architecture.md#observation-contracts) requires a consumer for each output.

Current theory and lifted experiments do not use the solver's distance KDE in their scientific results. Matched relaxation uses energy budgets, state and energy stopping, and [independent terminal peak measurements](../experiments/paper_theory/evidence/peak_observations.py). Archived operator and release-clock readers can use stored pathway and polarization values. The [microscopic estimator](../src/ehk/metrics/density.py) supplies the idea of linear mass assignment followed by a zero-padded FFT. Its sampling, reference distributions, bandwidth, 256-point output grid and finite-grid normalization belong to a [different protocol](../src/ehk/metrics/protocol.py).

## Choosing the bin spacing

Let $G$ be `resolution.distance_grid_size`, $W$ the opinion domain width,
$h_{min}$ the minimum bandwidth, and $s$ the number of subdivisions per
output interval. The padded distance interval is $[-4h_{min}, W+4h_{min}]$.
For $s>0$, the histogram has $M=1+(G-1)s$ nodes and spacing
$\Delta=(W+8h_{min})/((G-1)s)$. Each native distance deposits its
mass on the two neighboring nodes in proportion to its fractional
distance from them. The KDE is evaluated at every $s$-th node.

For the model defaults $W=2$, $G=512$ and $h_{min}=0.02$, the interval
is $[-0.08, 2.08]$. The 241 physical cells in matched relaxation play
no role in setting these spacings.

| Subdivisions | Intervals | Nodes | Distance spacing |
| ---: | ---: | ---: | ---: |
| 4 | 2044 | 2045 | 0.00105675147 |
| 8 (model default) | 4088 | 4089 | 0.000528375734 |
| 16 | 8176 | 8177 | 0.000264187867 |

The spacing describes the numerical grid. It gives no universal bound on
the error of a polarization score. Zero selects direct Gaussian summation
without a histogram.

Choose the setting in the experiment's request builder.

```python
from theory.parameters import Parameters
from theory.runtime.measure import measure_request

request = measure_request(
    "polarization-check", Parameters(opinion_method="measure_moving"),
    observable_fields=("polarization",), distance_kde_subdivisions=8,
)
```

For `kinetic_request`, pass `KineticResolution(distance_grid_size=512,
distance_kde_subdivisions=8)` and select the observable explicitly.
For raw solver requests use `resolution.distance_kde_subdivisions`.
For Go use `request.Resolution.DistanceKDESubdivisions`.
Doubling $s$ halves the spacing and increases FFT workspace.
These settings do not change the separately defined microscopic KDE
or the terminal peak estimator.

## Where a grid is sufficient

For a fixed grid of $B$ cells, the solver groups distances by index lag. With masses $m_i$, the zero-lag weight is $\sum_i m_i^2$ and positive lag $k$ has weight $2\sum_i m_i m_{i+k}$. A zero-padded autocorrelation of length at least $2B-1$ gives the same weights in real arithmetic. Floating-point reduction order changes. The lag spacing and the evaluation spacing generally differ, so a convolution on the lag grid alone does not evaluate the KDE on the required output points.

For the [moving representation](measure-moving-runtime.md), two supports in the same physical cell can have positive separation, and equal cell lags can yield different distances. Replacing the native state with `projected_rho` changes the distance law. The FFT estimator bins **actual distances** only for the observed density. With $S$ support slots and $M$ fine-grid nodes, streaming the weighted pairs into a histogram and convolving costs $O(S^2+M\log M)$. This cost describes the ordinary case. The score is still an approximation.

The conditional mean used by the clustered reference switches to the tolerance
when the normalized distant-pair mass is at most $10^{-15}$. Near this cutoff,
a last-bit change in summation order can select a different reference. If the
threshold lies within the roundoff margin, the moving estimator sums the
ordered pair masses in row-major order and stably sorts the nonzero tail by
distance to reproduce the direct decision. The observed density still uses
the FFT. The extra work is confined to this cutoff check. Increasing $s$
alone cannot resolve a reference change.

## Reproducing the snapshot check

The check used the `matched_relaxation` plan at model `87faa58`, micro `e214bf8` and meso `d01b7a1` with the original per-step polarization output. The HK Random moving finite-list run with seed 17001 was still running and was excluded. For each of the other 63 pair records, use [read_record](../src/common/io/records.py) and select every frame with native `rho` in `result.pair.frames`, including the initial and terminal frames. Compare against `result.pair.polarization[step]`. This yields 200 fixed snapshots from 16 baselines and 404 moving snapshots from 15 baselines and 32 short controls.

1. Use all ordered pairs including self-pairs with weights $m_i m_j$. Aggregate equal distances, then divide by total pair mass. Fixed distances are $|i-j|$ times the first axis increment. Moving distances are $|x_i-x_j|$ from each frame's native `positions`. Keep the original distances and weights for all moment and threshold calculations.
2. Evaluate on 512 equally spaced points from $-0.08$ to $2.08$. The observed density is the weighted sum of normalized Gaussian kernels $K_h(z)=\exp(-z^2/(2h^2))/(\sqrt{2\pi}h)$, with $h=\max(0.02,\sigma_d\,500^{-1/5})$ using population standard deviation. The random reference uses uniform masses on the 241 fixed cells and its own bandwidth by the same rule. The clustered reference places half the mass at zero and half at $L$, the conditional mean distance for $d\ge0.4$ (use $0.4$ when that tail mass is at most $10^{-15}$). Its bandwidth uses $\sigma=L/2$.
3. Keep both reference densities direct. Floor each density at $10^{-13}$ in the Jensen–Shannon integrand, use natural logs and trapezoidal integration without a second density normalization, and take the square root of the nonnegative divergence. For observed, clustered and random densities $F,C,R$, use $P=\operatorname{clip}_{[0,1]}(1-D(F,C)/\max(D(C,R),10^{-15}))$.
4. For the candidate observed density, set $M=1+511s$ on the same padded interval. Assign each distance's weight linearly to the two enclosing nodes. Convolve with the Gaussian at all offsets from $-(M-1)$ through $M-1$ in grid units. Pad to at least $3M-2$ samples for linear convolution. Use the central $M$ values, clamp negative FFT roundoff only, and take every $s$-th value starting at index zero. The Go implementation equivalently embeds the symmetric kernel at positive and negative offsets in a circulant array of length at least $2M-1$. It evaluates a single distance analytically as one Gaussian. Histogram entries are masses, so no grid-spacing factor multiplies the convolution.

## Results and interpretation

The direct float64 reconstruction with NumPy 2.5.5 and SciPy 1.18.1 agreed with the recorded Go polarization to within $1.34\times10^{-15}$ on fixed snapshots and $2.05\times10^{-14}$ on moving snapshots. All errors below use the recorded Go value as the reference and weight each saved frame equally.

On the fixed grid, the maximum absolute error with FFT autocorrelation followed by direct KDE was $1.25\times10^{-13}$. This check doubled the positive lags, clamped negative roundoff to zero and normalized the weights to unit sum. Recomputing moving polarization from the 241-cell projection gave errors up to $0.005974$. At step 1000 for Deffuant Opinion4, finite lists, seed 17000, projection changed $0.79924147$ to $0.80075595$. A threshold at 0.8 would change sides, even though this study does not stop on polarization.

For the 404 moving snapshots, maximum absolute errors with $s=1,4,8,16$ were respectively $4.88\times10^{-5}$, $3.21\times10^{-6}$, $7.77\times10^{-7}$ and $1.91\times10^{-7}$. At $M=4089$ the median was $4.66\times10^{-8}$ and the 95th percentile was $5.96\times10^{-7}$. The check covers saved snapshots only.

The Go estimator with $s=8$ was also checked against the saved Go polarization values.

| Grid | Frames | Median absolute error | 95th percentile | Maximum |
| --- | ---: | ---: | ---: | ---: |
| Fixed | 200 | 4.99e-8 | 5.37e-7 | 7.62e-7 |
| Moving | 404 | 4.66e-8 | 5.96e-7 | 7.77e-7 |

The sampled classifications agreed at 0.6, 0.8, 0.9 and 0.95. This does not establish first-passage or signed pathway agreement over unobserved steps. The bound on the real-arithmetic density error at spacing $\Delta$ for a unit-mass mixture with fixed bandwidth $h$ is $\Delta^2/(8\sqrt{2\pi}h^3)$. The observed bandwidth range was approximately 0.096–0.144. Smaller bandwidths, nearly degenerate states and small JS normalization denominators deserve a direct check. The table gives empirical errors for polarization only.

## Measurement cost

Run the following in the mesoscopic checkout.

```sh
go test ./kinetic/statistics -run '^$' -bench '^BenchmarkDistanceKDE$' -benchtime=500ms -count=3 -cpu=1
```

The fixture uses 241 cells, 482 moving slots with distinct nonuniform distances, and 512 density evaluation points. Each moving observation includes geometry refresh, the density and both JS comparisons. The one-time uniform reference is outside the timed loop. On an i7-11800H, median single-thread measurements were 1.80 ms direct and 0.55 ms binned for fixed cells, 872 ms direct and 1.19 ms binned for moving slots. Sparse and clustered states can give very different timings. After adding the cutoff check, another three-run median with a concurrent simulation and test suite was 1.96 ms versus 0.60 ms on the fixed grid and 919 ms versus 1.47 ms on the moving grid. These numbers describe one polarization measurement. Matched relaxation saves time by omitting it entirely.
