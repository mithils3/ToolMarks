"""Print every result of the paper that follows from the stored losses.

python -m analysis
"""

from analysis import controls, detectors, known_answers, public_models, trend, what_the_test_reads

for module in (known_answers, public_models, controls, detectors, what_the_test_reads, trend):
    print(f"\n{'=' * 20} python -m {module.__name__} {'=' * 20}\n")
    module.main()
