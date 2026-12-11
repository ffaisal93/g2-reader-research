"""Same selector recipe, with expert supervision matched to its reading graph."""
from systems.b215_balanced_pair_selector.data import ROOT,SOURCE,SYSTEM,user
HERE=ROOT/'experiments/b219_matched_pair_selector';BANK=ROOT/'experiments/b217_selected_expert_pairs'
def main():
 import systems.b215_balanced_pair_selector.data as shared
 shared.HERE=HERE;shared.BANK=BANK;shared.main()
if __name__=='__main__':main()
