# Simple co-kriging with a shared spatial correlation

**Design proposal, not an implemented API.** GaussianFFT will support up to
ten named fields as peers. For example, a reservoir model can use porosity
measurements from one set of wells and permeability measurements from another
to predict both properties on the same grid. For flow simulation, it can
instead produce matched realizations: each simulated porosity grid belongs
with the permeability grid from the same draw.

## What we simplify

| Design choice | What it permits and what it rules out |
| --- | --- |
| One stationary spatial correlation for all fields | Fields may have different units, means and variances, but they share the same spatial ranges, anisotropy and smoothness. There are no separate spatial models for individual fields or field pairs. |
| One constant field correlation matrix | A field pair may be positively correlated, negatively correlated or uncorrelated. Its relation cannot vary by region or have different strengths at different spatial scales independently of the shared spatial correlation. |
| Simple co-kriging with supplied parameters | Users supply each field's constant mean and standard deviation, the spatial model and the field correlation matrix. We do not fit cross-variograms, estimate trends or implement ordinary co-kriging in this design. |
| Point observations with independent errors | Each reading has its own location and error standard deviation in its field's units. Fields need not be sampled together. Shared instrument biases and correlated measurement errors are not modeled. |

These choices restrict the **model**, not which fields can be outputs. A caller
can request any subset of fields without discarding observations of the rest.

## Covariance model

For $p$ fields, let $Z_a(s)$ be the value of field $a$ at location $s$, with
mean $m_a$ and standard deviation $\sigma_a>0$. Supply a $p\times p$
correlation matrix $Q$ in the declared field order. Require it to be symmetric,
have unit diagonal and be positive definite. The last condition deliberately
excludes exact linear dependencies in the first version. At ten fields there
are 45 distinct pairwise correlations: checking that each lies between $-1$
and $1$ is not enough to validate the matrix as a whole.

Let $r(h)$ be the shared spatial correlation at displacement $h$, normalized
so $r(0)=1$. Define the same-site field covariance $B$ and the covariance at
any pair of locations by

$$
B_{ab}=\sigma_a Q_{ab}\sigma_b,\qquad
\operatorname{Cov}\bigl(Z_a(s),Z_b(t)\bigr)=B_{ab}\,r(s-t).
$$

This is a *separable* covariance: the field pair determines the amplitude,
and the displacement determines the spatial factor. For example, if porosity
and permeability have same-site correlation $0.7$, then at a separation
where $r(h)=0.5$ their cross-correlation is $0.35$. Both fields' own
correlations at that separation are $0.5$. If permeability needs a shorter
range than porosity, changing the entry in $Q$ cannot achieve that.

## Prediction

Pool the observations across fields. Reading $i$ has a field index $f_i$,
location $s_i$, observed value $d_i$ and error standard deviation $\tau_i$.
Let $N$ be the number of readings used in the solve. The $N\times N$
observation covariance $K$ and centered data vector $y$ are

$$
K_{ij}=B_{f_i f_j}\,r(s_i-s_j)+\delta_{ij}\tau_i^2,
\qquad y_i=d_i-m_{f_i}.
$$

The error term is added only on the diagonal: two instruments at the same
location can measure correlated fields without having correlated errors.
Factor $K$ and solve $K\alpha=y$ once for this observation set.

At grid location $t$, form one observation-to-target covariance column per
requested field $a$: $H_{ia}(t)=B_{f_i a}\,r(s_i-t)$. If $T$ is the ordered
list of requested fields, their predicted values and prediction-error
covariance at $t$ are

$$
\widehat Z_T(t)=m_T+H(t)^T\alpha,\qquad
V_T(t)=B_{TT}-H(t)^T K^{-1}H(t).
$$

Here $B_{TT}$ selects the requested rows and columns of $B$; inverse notation
denotes solves with the existing factor. Return a prediction grid per
requested field and, optionally, its standard deviation from the diagonal of
$V_T$. This is uncertainty in the **latent field**, not in a future noisy
reading. For Gaussian fields and Gaussian errors these expressions give the
conditional mean and covariance.

The factorization cost depends on the **combined observation count**, not
just the field count. Going from two to ten fields at 100 readings per field
grows a dense system from 200 to 1,000 rows: about 25 times the matrix storage
and 125 times the factorization work. With a fixed total of 200 readings,
the factor stays the same size. With local neighborhoods, these counts apply
per neighborhood; all requested outputs there share the same factor.

## Joint conditional simulation

Independent scalar simulations, even with correct means and variances, do
not preserve the dependence needed for a flow simulation. Generate each
matched realization as follows:

1. Factor the small field covariance as $B=LL^T$. Draw $p$ independent,
   zero-mean, unit-variance Gaussian fields with spatial correlation $r$.
   Stack their values at $s$ into $U(s)$ and set $Z^*(s)=m+LU(s)$. The same
   mixing matrix at every site gives the unconditional draw covariance
   $L[r(s-t)I]L^T=B\,r(s-t)$.
2. Form a synthetic reading for each actual observation using the matching
   field of **that draw** and fresh independent Gaussian measurement noise:
   $d_i^*=Z^*_{f_i}(s_i)+\epsilon_i^*$, with error variance $\tau_i^2$.
3. Solve $K\beta=d-d^*$ and return
   $Z_T^*(t)+H(t)^T\beta$ for the requested fields. This corrects the joint
   draw, not the mean maps. Reuse the observation factor across realizations;
   draw fresh fields and measurement errors each time.

## Fit with the existing code

Keep the [scalar prediction and simulation entry points](../gaussianfft/_kriging/api.py)
and their return types unchanged. Separate co-kriging entry points can accept
an ordered collection of named fields and a matching $Q$. Use the existing
[observation representation](../gaussianfft/_kriging/observation_data.py)
for each sampled field; add field indices when pooling readings internally.

The [scalar covariance interface](../gaussianfft/_kriging/covariance.py)
already evaluates unit-variance spatial correlations and generates
unconditional grids. Use a stationary implementation for $r$. The new logic
is the field-pair scaling when building $K$ and $H$, and the mixing of scalar
draws by $L$. Follow the [simple kriging workflow](../gaussianfft/_kriging/kriging_toolkit.py)
for grid geometry, neighborhood selection, factor reuse and interpolation of
simulated grids at observation locations. Size neighborhoods and batches for
the pooled readings, not the observation count of one field.

Two useful implementation checks follow directly from the model: with
$Q=I$, predictions and variances must agree with separate scalar simple
kriging of each standardized field using the same observations; consistently
reordering fields and the rows and columns of $Q$ must only reorder outputs.
