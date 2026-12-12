"""Recompute panels A and C while preserving the historical panels for comparison."""
from . import inputs
from .model import readout, simulate


def revised_panel_rows(odor_file, comparisons, raster_scores, *, model_seed=1, noise_seed=2026):
    """Return Figure 2 rows and test rasters. No external source vectors are exported."""
    updated_comparisons = [r for r in comparisons if
                           r['representation'] != 'Original' or r['modality'] == 'Audio']
    updated_targets = [r for r in raster_scores if r['modality'] == 'Audio']
    rasters = {}

    def add_panel(modality, clean, test, trained, displayed):
        # Both protocols record a clean reference immediately after each training sniff.
        gamma = simulate(clean, test, deferred=False, seed=model_seed)
        scores = readout(gamma, len(clean), deferred=False)[0]
        first_test = 10 * len(clean)
        rasters[modality] = gamma[first_test:first_test + 5]
        for label in displayed:
            column = trained.index(label)
            for cycle, val in enumerate(scores[:, column], 1):
                score = round(float(val), 2)
                updated_comparisons.append(dict(modality=modality, representation='Original',
                                                template=str(label), gamma_cycle=cycle, similarity=score))
                if label == trained[0]:
                    updated_targets.append(dict(modality=modality, gamma_cycle=cycle, similarity=score))

    odors, _ = inputs.odor_vectors(odor_file)
    # First toluene test at 40%, with the same preceding level draws as the seeded sweep.
    tests = inputs.corrupt(odors[:1], inputs.LEVELS[:5], 1, 15, noise_seed)
    # The fifth draw in this list is the 40% draw. Only that test is presented.
    add_panel('Odors', odors, tests[4:5], inputs.ODORS,
              ['Toluene', 'Ammonia', 'Acetone', 'Benzene', 'Methane'])

    labels = inputs.DIGIT_PCA
    digits = inputs.digits()[labels]  # First exemplar of each class in D, as raw 8 x 8 pixels.
    # The archive helper applies corruption in whichever coordinate system it is given.
    # Its first draw restores D's 12 replacement indices and values before quantization.
    clean, noisy = inputs.joint_quantize(digits, inputs.digit_pca_tests(digits, noise_seed))
    add_panel('Images', clean, noisy[:1], labels, labels[:5])
    return updated_comparisons, updated_targets, rasters
