# ruff: noqa  (one-off derivation script, kept verbatim for traceability)
import json,sys,hashlib,math,statistics as st
tw_p,rg_p,out=sys.argv[1:4]
sha=lambda p: hashlib.sha256(open(p,"rb").read()).hexdigest()
M=lambda x: sum(x)/len(x)
R=lambda x: round(x,4)
tw=json.load(open(tw_p)); rg=json.load(open(rg_p))
cells={}
# ---- twoobj
P=tw["per_seed"]
key=lambda c:(c["slot"],c["mode"],c["carrier"],c["source_layer"],c["target_layer"],c["condition"])
idx=[{key(c):c for c in s["cells"]} for s in P]
T={"source":{"file":tw_p.split("/")[-1],"sha256":sha(tw_p),"code_sha256":tw["code_sha256"]},"seeds":tw["config"]["seeds"],"n_profiles":tw["config"]["n_profiles"]}
T["baselines_correct_per_seed"]={k:[s["baselines"][k]["correct"] for s in P] for k in P[0]["baselines"]}
T["baselines_total"]=P[0]["baselines"]["full_text"]["total"]
T["blocking_checks_all_passed"]=all(v.get("passed",True) for s in P for v in s["checks"].values() if isinstance(v,dict) and "passed" in v)
for name,k in {"two_slot_replace_b0_intact":("two_slot","replace","filler",0,0,"intact"),"two_slot_replace_b0_deranged":("two_slot","replace","filler",0,0,"deranged"),"two_slot_replace_b0_swapped":("two_slot","replace","filler",0,0,"swapped"),"two_slot_replace_b0_single_first":("two_slot","replace","filler",0,0,"single_change_first"),"two_slot_replace_b0_single_second":("two_slot","replace","filler",0,0,"single_change_second"),"two_slot_addnorm_b0_intact":("two_slot","add_norm","filler",0,0,"intact"),"two_slot_addnorm_b4_intact":("two_slot","add_norm","filler",4,4,"intact"),"colour_first_replace_b0":("colour_slot_first","replace","filler",0,0,"intact"),"colour_second_replace_b0":("colour_slot_second","replace","filler",0,0,"intact"),"colour_second_replace_b4":("colour_slot_second","replace","filler",4,4,"intact")}.items():
    T[name+"_acc_per_seed"]=[R(i[k]["accuracy"]) for i in idx]
T["colour_second_replace_b4_acc_per_query_object_per_seed"]=[[R(q["accuracy"]) for q in i[("colour_slot_second","replace","filler",4,4,"intact")]["per_query"]] for i in idx]
one=[k for k in idx[0] if k[0]=="one_slot"]
dk=[k for k in one if k[5]=="deranged"]
T["one_slot_n_cells"]=len(dk)
diffs=[i[k[:5]+("intact",)]["accuracy"]-i[k]["accuracy"] for k in dk for i in idx]
T["one_slot_acc_intact_minus_deranged_min_max"]=[R(min(diffs)),R(max(diffs))]
ia=[i[k[:5]+("intact",)]["accuracy"] for k in dk for i in idx]
T["one_slot_intact_acc_min_max"]=[R(min(ia)),R(max(ia))]
pm=[i[k]["paired_intact_minus_deranged"]["mean"] for k in dk for i in idx]
T["one_slot_paired_logp_abs_max_per_seed_cell"]=R(max(abs(x) for x in pm))
T["one_slot_paired_logp_abs_max_seed_mean"]=R(max(abs(M([i[k]["paired_intact_minus_deranged"]["mean"] for i in idx])) for k in dk))
b0=("one_slot","replace","filler",0,0)
T["one_slot_replace_b0_filler_kl_intact_seed0"]=idx[0][b0+("intact",)]["mean_kl_carrier_to_grafted"]
T["one_slot_replace_b0_filler_kl_random_seed0"]=idx[0][b0+("random",)]["mean_kl_carrier_to_grafted"]
T["zero_graft_b0_filler_mean_max_abs_logit_change_seed0"]=P[0]["checks"]["delimiter_zero_by_layer"]["filler"]["0"]["mean_max_abs_label_logit_change"]
pr=tw["probes"]["source_delimiter"]
T["probe_delimiter_acc_by_block"]={L:{t:R(v[t]["test_accuracy"]) for t in("first","second","pair")} for L,v in pr.items()}
T["probe_delimiter_perm_p_max"]=max(v[t]["permutation_null"]["p_value"] for v in pr.values() for t in("first","second","pair"))
T["probe_first_colour_token_second_colour_acc_by_block"]={L:R(v["second"]["test_accuracy"]) for L,v in tw["probes"]["source_first_colour"].items()}
sv=tw["probes"]["sensitivity"]
T["probe_sensitivity_baseline_detectable"]=sv["baseline_detectable"]; T["probe_sensitivity_amplitude_acc"]=[[a["amplitude"],a["test_accuracy"]] for a in sv["amplitudes"]]
T["rows_out"]=tw["config"]["rows_out"]
cells["twoobj_full2"]=T
# ---- ridge
G={"source":{"file":rg_p.split("/")[-1],"sha256":sha(rg_p),"code_sha256":rg["code_sha256"]},"seeds":rg["completed_seeds"],"n_names":len(rg["names"]),"x_positive_control":rg["x_positive_control"],
   "x_positive_control_min":min(e["accuracy"] for v in rg["x_positive_control_by_sender_block"].values() for e in v),"cells":{}}
G["rows_per_cell_per_seed"]=None; ctrl={}
for s in rg["per_seed"]:
    for reg,Rg in s["regimes"].items():
        for tl,sc in Rg["shared_controls"].items():
            for k,v in sc.items(): ctrl.setdefault(reg,{}).setdefault(str(tl),{}).setdefault(k,[]).append(v["correct"])
        ctrl[reg].setdefault("native_accuracy",{})
        for tl,a in Rg["checks"]["native_accuracy"].items(): ctrl[reg]["native_accuracy"].setdefault(tl,[]).append(R(a))
        for c in Rg["cells"]:
            for rk,g in c["game"].items():
                co=g["conditions"]; p=g["paired_intact_minus_deranged"]; per=p["per_name_means"]
                lp=[x["logp_correct"] for x in per]; ac=[x["accuracy"] for x in per]
                e=G["cells"].setdefault("|".join([reg,c["site"],"S%s"%c["sender_layer"],"T%s"%c["target_layer"],"rank_%s"%rk]),{k:[] for k in("intact_acc","deranged_acc","deranged_in_candidates_acc","shuffled_fit_acc","intact_logp_minus_no_message","deranged_logp_minus_no_message","paired_logp","t_by_name_logp","frac_names_logp_positive","frac_names_acc_positive","donor_follow","donor_follow_no_message","donor_present","alpha_per_fold","r2_centred_held_out")})
                G["rows_per_cell_per_seed"]=co["intact"]["total"]
                e["intact_acc"].append(R(co["intact"]["accuracy"])); e["deranged_acc"].append(R(co["deranged"]["accuracy"])); e["deranged_in_candidates_acc"].append(R(co["deranged_in_candidates"]["accuracy"])); e["shuffled_fit_acc"].append(R(co["shuffled_fit"]["accuracy"]))
                e["intact_logp_minus_no_message"].append(R(co["intact"]["delta_logp_vs_no_message"])); e["deranged_logp_minus_no_message"].append(R(co["deranged"]["delta_logp_vs_no_message"]))
                e["paired_logp"].append(R(p["logp_correct"])); sd=st.stdev(lp); e["t_by_name_logp"].append(R(M(lp)/(sd/math.sqrt(len(lp)))) if sd>0 else None)
                e["frac_names_logp_positive"].append(R(sum(x>0 for x in lp)/len(lp))); e["frac_names_acc_positive"].append(R(sum(x>0 for x in ac)/len(ac)))
                e["donor_follow"].append(R(co["deranged"]["donor_follow_rate"])); e["donor_follow_no_message"].append(R(co["deranged"]["donor_follow_rate_no_message"])); e["donor_present"].append(co["deranged"]["donor_present"])
                if reg=="held_out_names":
                    f=c["held_out_name_folds"]; e["alpha_per_fold"].append([x["alpha"] for x in f]); e["r2_centred_held_out"].append(R(M([x["ranks"][rk]["reduced_rank"]["held_out"]["r2_centred"] for x in f])))
                else:
                    f=c["seen_names_fit"]; e["alpha_per_fold"].append([f["alpha"]]); e["r2_centred_held_out"].append(R(f["ranks"][rk]["reduced_rank"]["held_out"]["r2_centred"]))
G["shared_controls_correct_per_seed"]=ctrl
cells["ridge_bridge_full"]=G
cells["_notes"]="Derived cells. t_by_name_logp is mean/SE over per-name paired means (names in one fold share donors and distractors, so not independent). Lists are per seed in the order of 'seeds'."
json.dump(cells,open(out,"w"),indent=1,sort_keys=True)
print(len(G["cells"]),"ridge cells")
