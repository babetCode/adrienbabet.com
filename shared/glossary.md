% Single source of glossary terms; included by sites/<book>/glossary.md
:::{glossary}  
Anteroposterior
: (Of a direction or axis) front to back, along the line a person faces. Contrast {term}`mediolateral`.

Centre of Pressure
: (Of a body standing on a surface) the point where the resultant of the vertical ground reaction forces acts; abbreviated COP. A {term}`force plate` measures its position over time.

Coefficient of Variation
: (Of a positive quantity) its standard deviation divided by its mean, often given as a percentage: spread relative to size.

Covariance Matrix
: (Of a random vector) the square matrix whose $(i, j)$ entry is the covariance of the $i$th and $j$th components. Its diagonal holds the variances, and it is symmetric and positive semi-definite.

Definition 
: (Of a term) a set of requirements which are necessary and sufficient to be in the category labeled by the term.  

Eigenvalue
: (Of a square matrix $A$) a scalar $\lambda$ such that $A\mathbf{v} = \lambda\mathbf{v}$ for some nonzero vector $\mathbf{v}$, called an eigenvector.

Force Plate
: A platform that measures the forces and moments exerted on it, from which the {term}`centre of pressure` is computed.

Mann–Whitney U Test
: A rank-based test of whether values from one of two independent samples tend to be larger than values from the other, without assuming normality.

Mean Square Displacement
: (Of a trajectory) the average squared distance moved over a time lag $\Delta t$, as a function of that lag: $\langle \Delta r^2 \rangle(\Delta t)$.

Mediolateral
: (Of a direction or axis) side to side, across the line a person faces. Contrast {term}`anteroposterior`.

p-Value
: (Of a test statistic) the probability, if the null hypothesis were true, of a result at least as extreme as the one observed.

Postural Sway
: The small, continual movement of the body while standing still, usually measured through the {term}`centre of pressure`.

Power Spectral Density
: (Of a signal) the distribution of its variance (power) over frequency; integrating it over all frequencies gives the variance.

Prediction Ellipse
: (Of a bivariate sample, at a level such as 95%) the ellipse expected to contain that fraction of new points from the same normal distribution. Its axes lie along the eigenvectors of the {term}`covariance matrix`, with lengths set by the {term}`eigenvalues <eigenvalue>`.

Proprioception
: The sense of the body's position and movement, from receptors in muscles, tendons, joints and skin.

Random Walk
: A process whose position is the sum of independent random steps; its {term}`mean square displacement` grows in proportion to time.

Romberg Quotient
: (Of a balance measure) its value with the eyes closed divided by its value with the eyes open: how much a person relies on vision to stand still.

Scaling Exponent
: (Of a process whose {term}`mean square displacement` grows as $\Delta t^{2H}$) the exponent $H$. $H = 0.5$ is an uncorrelated {term}`random walk`; above 0.5 the process is persistent (movement tends to continue in the same direction), below 0.5 anti-persistent (it tends to reverse).

Sensor Fusion
: Combining measurements from several sensors into one estimate, weighting each by how reliable it is.

Sensory Re-weighting
: Shifting reliance among the senses that control balance (vision, {term}`proprioception` and the {term}`vestibular system`) toward those that stay reliable when others are degraded; the nervous system's {term}`sensor fusion`.

Stabilogram Diffusion Analysis
: Treating the {term}`centre of pressure` as a {term}`random walk` and plotting its {term}`mean square displacement` against time lag. Straight lines fitted at short and long lags give diffusion coefficients and {term}`scaling exponents <scaling exponent>`, and meet at the critical time.

Statokinesigram
: The path the {term}`centre of pressure` traces in the horizontal plane during a balance trial.

Vestibular System
: The sense organs of the inner ear that detect rotation and linear acceleration of the head, including gravity.

Welch's Method
: An estimate of the {term}`power spectral density` that averages the periodograms of overlapping, windowed segments of a signal, trading frequency resolution for less noise.

Well-Founded
: (Of a structure) all terms within the structure are either primitive, or {term}`defined <definition>` in terms of primitives (there are no infinitely descending chains of definitions).

Wilcoxon Signed-Rank Test
: A rank-based test of whether paired differences are centred on zero, without assuming normality.
:::
