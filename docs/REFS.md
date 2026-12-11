The Arrhenius equation exhibits structural non-identifiability when \(R\) is treated as a free parameter, leaving only the pre-exponential factor \(A\) and the ratio \(B = E_a / R\) uniquely recoverable from kinetic data.
Your diagnosis correctly isolates the two distinct mathematical issues governing this parameter estimation problem:

1. Exact Scale Degeneracy (3-Parameter Form)

In the standard formulation \(k(T) = A \exp\left(-\frac{E_a}{RT}\right)\), multiplying both \(E_{a}\) and \(R\) by any non-zero scalar \(\alpha \) leaves the rate constant \(k(T)\) invariant:
\(\frac{\alpha E_{a}}{\alpha R}=\frac{E_{a}}{R}\)
Because the Jacobian with respect to \([A, E_a, R]\) has a rank of at most \(2\), the Fisher Information Matrix is singular. Any optimization without artificial bounds drifts along the contour \(E_a / R \approx 823.36\).

2. High Parameter Correlation in the Reparameterized Model (2-Parameter Form)

Collapsing the ratio into a single identifiable parameter \(B = E_a / R\) resolves the rank deficiency (\(\text{rank} = 2/2\), condition number \(=11.7\)). However, in \(k(T) = A \exp(-B / T)\), \(A\) and \(B\) naturally exhibit strong positive covariance when \(T\) is sampled over a narrow experimental range:
• Increasing \(B\) steepens the exponential decay, depressing \(k(T)\) across the temperature window.
• Increasing \(A\) scales \(k(T)\) upward to compensate for that drop.
Because the experimental temperature range is typically restricted (e.g., \(1/T\) does not extrapolate close to \(0\)), the estimator relies on shifting both \(A\) and \(B\) together to pivot the curve around the centroid of the data, triggering the \(r \ge 0.98\) correlation warning despite accurate parameter recovery (\(0.18\%\) error).

Practical Fix: Temperature Centering

To eliminate the high correlation between \(A\) and \(B\) without changing the physical model, reparameterize around a reference temperature \(T_{\text{ref}}\) near the center of your dataset (such as the harmonic or arithmetic mean of \(T\)):
\(k(T)=k_{\text{ref}}\exp \left[-B\left(\frac{1}{T}-\frac{1}{T_{\text{ref}}}\right)\right]\)
• Orthogonalizes the Jacobian: The partial derivatives with respect to \(k_{\text{ref}}\) and \(B\) become nearly orthogonal around \(T_{\text{ref}}\), dropping the correlation coefficient \(r\) well below the \(0.98\) threshold.
• Preserves exact recovery: You can algebraically recover the standard pre-exponential factor afterward via \(A = k_{\text{ref}} \exp(B / T_{\text{ref}})\).
If you'd like to verify how this affects your evaluator's warning thresholds, share:
• Your temperature array (\(T\)) or min/max range
• The evaluator's exact warning criteria (e.g., correlation or covariance limits)
I can compute the exact correlation drop and condition number for a centered parameterization.

