from __future__ import annotations

from _demo_support import print_demo, run_classification_demo, run_extraction_demo, run_translation_review_demo


def main() -> None:
    print_demo("Classification demo", run_classification_demo())
    print()
    print_demo("Eligibility extraction demo", run_extraction_demo())
    print()
    print_demo("Translation-assisted review demo", run_translation_review_demo())


if __name__ == "__main__":
    main()