"""Run the follow-up separately after finishing the original matrix."""
from scripts import deep_check,deep_validate,deep_bench,deep_probe
if __name__=='__main__':
    for module in (deep_check,deep_validate,deep_bench,deep_probe):
        module.main(relay=True)
