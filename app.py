from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd
import streamlit as st

import demo

DATASETS = {
    "ood": demo.ROOT / "data_experiment_3",
    "holdout": demo.ROOT / "data_experiment_3_holdout",
}
DATASET_TEXT = {
    "ood": "out-of-distribution test set (a template never used in training)",
    "holdout": "held-out template (written after every design choice was frozen)",
}
MODELS = {  
    5: demo.ROOT / "artifacts" / "experiment_3" / "gcn_L5" / "seed_7",
    4: demo.ROOT / "artifacts" / "experiment_3_depth" / "gcn_L4" / "seed_7",
    3: demo.ROOT / "artifacts" / "experiment_3_depth" / "gcn_L3" / "seed_7",
    2: demo.ROOT / "artifacts" / "experiment_3_depth" / "gcn_L2" / "seed_7",
}
DEPTH_TEXT = {
    5: "Selected model: detects every family and explains every alert exactly.",
    4: "Detects every family, but most PassRole + Lambda alerts get no explanation (one hop short).",
    3: "Misses about half of the cross-role and PassRole risks: the trust half is too far away.",
    2: "Too shallow: misses most conjunctive risks and raises false alerts.",
}

SCENARIOS = {
    "Cross-role assumption — risk spread over two policies": ("100000004384", "risk", "ood", None),
    "Privilege escalation — PassRole + Lambda": ("100000004778", "risk", "ood", None),
    "Safe look-alike — trust without permission": ("100000002483", "lookalike", "ood", None),
    "Safe look-alike — Lambda without invoke": ("100000002448", "lookalike", "ood", None),
    "Missing MFA condition on sensitive data": ("100000003994", "risk", "ood", None),
    "Action wildcard": ("100000003124", "risk", "ood", None),
    "Resource wildcard": ("100000003545", "risk", "ood", None),
    "Held-out · new action pattern s3:Ge* (detected)": (
        "200000000562", "risk", "holdout",
        "New surface form never seen in training (`s3:Ge*`): detected and explained exactly."),
    "Held-out · PassRole + Lambda (partial explanation)": (
        "200000000884", "risk", "holdout",
        ("Detected, but the explanation omits `lambda:CreateFunction`: that permission is present in every "
        "training policy, so the model never learned to rely on it (thesis, Section 4.14.4).")),
    "Held-out · unconditioned secret access (missed)": (
        "200000000722", "risk", "holdout",
        ("Known miss: in training, unconditioned access to the secret was always cancelled by an explicit Deny, "
        "so every model learned it as safe. With an unseen S3 action instead, it is detected (Section 4.15.2).")),
    "Held-out · trust without MFA (missed by the GCN)": (
        "200000000846", "risk", "holdout",
        ("Known miss: every risky trust statement in training carried an MFA condition; this one has none. "
        "Adding the condition back gives 80/80 detections (Section 4.15.2).")),
}
NODE_COLORS = {  
    "principal": "#2a78d6",
    "policy": "#eb6834",
    "statement": "#1baf7a",
    "role": "#6250d6",
    "resource": "#eda100",
}
ALERT_RED, SAFE_GREEN, INK, MUTED = "#e34948", "#008300", "#0b0b0b", "#8a8984"



@st.cache_resource(show_spinner="Loading the model …")
def load_model(run: str):
    return demo.load(Path(run))


@st.cache_data
def load_account(dataset: str, account_id: str) -> dict[str, Any]:
    return demo.load_account(DATASETS[dataset], account_id)


def find_account(account_id: str) -> str | None:
    """Dataset that contains this account ID, if any."""
    for name, folder in DATASETS.items():
        if (folder / "accounts" / f"{account_id}.json").exists():
            return name
    return None


@st.cache_data(show_spinner="Reading the saved results …")
def validation_data() -> dict[str, Any]:
    """Summaries of the saved experiment artifacts, shown on the Validation tab."""
    out: dict[str, Any] = {"depth": [], "necessity": [], "aws": None}
    for depth in sorted(MODELS):
        run = MODELS[depth]
        try:
            report = json.loads((run / "training_report.json").read_text(encoding="utf-8"))
            xai = json.loads((run / "test_ood_xai.json").read_text(encoding="utf-8"))["xai_metrics"]
        except FileNotFoundError:
            continue
        scenario = report["test_ood"]["designated_policy_by_scenario"]
        out["depth"].append({
            "Layers": depth,
            "OOD F1": report["test_ood"]["policy_metrics"]["f1"],
            "False alerts": scenario["none"]["false_alerts"],
            "cross_assume": f"{scenario['cross_assume']['detected_risks']}/{scenario['cross_assume']['risk_policies']}",
            "passrole_lambda": f"{scenario['passrole_lambda']['detected_risks']}/{scenario['passrole_lambda']['risk_policies']}",
            "Exact explanations": f"{100 * xai['exact_mask_recovery_rate']:.0f} %",
        })
    for seed in (7, 17, 29):
        path = demo.ROOT / "artifacts" / "minimality" / "experiment_3" / "gcn_L5" / f"seed_{seed}" / "test_ood.json"
        if path.exists():
            summary = json.loads(path.read_text(encoding="utf-8"))["summary"]["all"]
            out["necessity"].append({
                "Seed": seed,
                "Explanations": summary["explanations"],
                "Selected statements": summary["selected_statements"],
                "Necessary (oracle)": f"{100 * summary['statement_necessary_oracle']:.0f} %",
                "Removal removes the risk": f"{100 * summary['full_removal_removes_all_findings']:.0f} %",
                "Removal removes the alert": f"{100 * summary['full_removal_removes_alert']:.0f} %",
            })
    aws = demo.ROOT / "artifacts" / "aws_simulator" / "report.json"
    if aws.exists():
        out["aws"] = json.loads(aws.read_text(encoding="utf-8"))
    return out


def analyse(model, policy_threshold: float, evidence_threshold: float, account: dict[str, Any]) -> dict[str, Any]:
    probability, evidence = demo.score(model, account)
    alert = probability >= policy_threshold
    ids = [s["id"] for s in demo.statements(account)]
    selected = [sid for sid in ids if alert and evidence[sid] >= evidence_threshold]
    return {"probability": probability, "alert": alert, "evidence": evidence, "selected": selected, "findings": demo.oracle(account)}


# ----------------------------------------------------------------------------
# Graph of the explanation
# ----------------------------------------------------------------------------
def explanation_graph(account: dict[str, Any], result: dict[str, Any], labels: dict[str, str], scale: float = 1.0) -> plt.Figure:
    graph = nx.DiGraph()
    layer: dict[str, int] = {}
    kind: dict[str, str] = {}

    def add(node: str, node_kind: str, node_layer: int) -> None:
        if node not in graph:
            graph.add_node(node)
            kind[node], layer[node] = node_kind, node_layer

    ranked = sorted(labels, key=lambda sid: -result["evidence"][sid])
    shown = result["selected"] or ranked[:3]
    edge_labels: dict[tuple[str, str], str] = {}
    add("role/dev", "principal", 0)
    add("pol-dev", "policy", 1)
    graph.add_edge("role/dev", "pol-dev")
    edge_labels[("role/dev", "pol-dev")] = "attached"
    roles = {p["id"]: p for p in account["principals"] if p["type"] == "role"}
    for sid in shown:
        _, statement = demo.find_statement(account, sid)
        node = f"{labels[sid]}\n{statement['actions'][0]}" + ("…" if len(statement["actions"]) > 1 else "")
        add(node, "statement", 2)
        graph.add_edge("pol-dev", node)
        edge_labels[("pol-dev", node)] = statement["effect"].lower()
        for arn in statement.get("resources", []):
            role = next((r for r in roles if arn.endswith(":" + r)), None)
            target = role or ("any resource (*)" if arn == "*" else demo._short_arn(arn))
            add(target, "role" if role else "resource", 3)
            graph.add_edge(node, target)
            edge_labels[(node, target)] = "on"
            if not role:
                continue
            trust_id = roles[role].get("trust_policy")
            if trust_id:
                for trusted in demo.statements(account, trust_id):
                    who = trusted.get("principals", [])
                    if trusted["effect"] == "Allow" and any(p in ("role/dev", "service/lambda.amazonaws.com") for p in who):
                        tnode = f"{trust_id}\naccepts {', '.join(p.removeprefix('service/') for p in who)}"
                        add(tnode, "policy", 4)
                        graph.add_edge(tnode, role)
                        edge_labels[(tnode, role)] = "trust of"
            for policy_id in roles[role].get("attached_policies", []):
                for perm in demo.statements(account, policy_id):
                    for arn2 in perm.get("resources", []):
                        if arn2 in account["sensitive_resources"]:
                            add(demo._short_arn(arn2), "resource", 4)
                            graph.add_edge(role, demo._short_arn(arn2))
                            edge_labels[(role, demo._short_arn(arn2))] = "can access"
    nx.set_node_attributes(graph, layer, "layer")
    position = nx.multipartite_layout(graph, subset_key="layer", align="vertical", scale=2.4)
    fig, ax = plt.subplots(figsize=(11, 4.6))
    selected_nodes = {n for n in graph if n.split("\n")[0] in {labels[s] for s in result["selected"]}}
    nx.draw_networkx_edges(graph, position, ax=ax, edge_color=MUTED, arrows=True, arrowsize=12, width=1.4, node_size=2600)
    for node_kind, color in NODE_COLORS.items():
        nodes = [n for n in graph if kind[n] == node_kind]
        nx.draw_networkx_nodes(
            graph, position, nodelist=nodes, ax=ax, node_color=color, node_size=2600, alpha=0.9,
            edgecolors=[ALERT_RED if n in selected_nodes else "white" for n in nodes], linewidths=[4 if n in selected_nodes else 2 for n in nodes],
        )
    nx.draw_networkx_edge_labels(graph, position, edge_labels=edge_labels, ax=ax, font_size=7 * scale, font_color=MUTED,
                                 bbox={"boxstyle": "round,pad=0.1", "fc": "white", "ec": "none"})
    nx.draw_networkx_labels(graph, position, ax=ax, font_size=7.5 * scale, font_color=INK,
                            bbox={"boxstyle": "round,pad=0.2", "fc": "white", "ec": "none", "alpha": 0.8})
    for node_kind, color in NODE_COLORS.items():
        ax.scatter([], [], c=color, s=80, label=node_kind)
    ax.scatter([], [], c="white", edgecolors=ALERT_RED, linewidths=2.5, s=80, label="selected by the model")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, -0.16), ncol=6, frameon=False, fontsize=8 * scale)
    ax.axis("off")
    fig.tight_layout()
    return fig


# ----------------------------------------------------------------------------
# Page
# ----------------------------------------------------------------------------
PRESENTATION_CSS = """
<style>
html, body, [class*="css"], .stMarkdown, .stCaption, p, li { font-size: 1.18rem !important; }
[data-testid="stMetricValue"] { font-size: 2.6rem !important; }
[data-testid="stMetricLabel"] p { font-size: 1.1rem !important; }
h1 { font-size: 2.4rem !important; }
button[data-baseweb="tab"] p { font-size: 1.15rem !important; }
[data-testid="stDataFrame"] { font-size: 1.05rem !important; }
</style>
"""


def verdict_badge(column, title: str, risky: bool, risky_text: str, safe_text: str) -> None:
    color = ALERT_RED if risky else SAFE_GREEN
    text = risky_text if risky else safe_text
    column.caption(title)
    column.markdown(
        f'<div style="background:{color};color:white;border-radius:10px;padding:0.55rem 0.9rem;'
        f'font-size:1.7rem;font-weight:700;display:inline-block">{text}</div>',
        unsafe_allow_html=True,
    )


def necessity_rows(model, policy_threshold: float, account: dict[str, Any], result: dict[str, Any], labels: dict[str, str]) -> list[dict[str, Any]]:
    """Remove each selected statement alone: does the risk disappear (oracle) and the alert (model)?"""
    from explain import _remove_statements

    before = {f["family"] for f in result["findings"]}
    rows = []
    for sid in result["selected"]:
        counterfactual = _remove_statements(account, {sid})
        after = {f["family"] for f in demo.oracle(counterfactual)}
        probability, _ = demo.score(model, counterfactual)
        removed = sorted(before - after)
        _, statement = demo.find_statement(account, sid)
        rows.append({
            "Statement": labels[sid],
            "Permission": ", ".join(statement["actions"][:2]) + (" …" if len(statement["actions"]) > 2 else ""),
            "Necessary (oracle)": "yes" if removed else "no",
            "Risk removed": ", ".join(demo.FAMILY_TEXT[f] for f in removed) or "none",
            "Model risk after removal": round(probability, 3),
            "Model alert": "gone" if probability < policy_threshold else "still raised",
        })
    return rows


def validation_tab() -> None:
    data = validation_data()
    st.subheader("Is the oracle right? Comparison with the official AWS IAM policy simulator")
    aws = data["aws"]
    if aws:
        a, b, c = st.columns(3)
        a.metric("Decisions compared", f"{aws['decisions_compared']:,}".replace(",", " "))
        b.metric("Agreement", f"{100 * aws['agreement_three_way']:.1f} %")
        c.metric("Disagreements", aws["disagreements_total"])
        st.dataframe(pd.DataFrame([{"Oracle → AWS": k, "Decisions": v} for k, v in aws["confusion_oracle_vs_aws"].items()]),
                     hide_index=True, width="stretch")
        st.caption(f"{aws['accounts']} sampled accounts, {aws['simulator_calls']} calls to iam:SimulateCustomPolicy; "
                   "11 actions × 7 request contexts. Role trust policies are not covered: the AWS simulator does not evaluate them.")
    else:
        st.info("Report `artifacts/aws_simulator/report.json` not found. Result in the thesis (Section 4.10): "
                "278 474 decisions on 100 accounts, 100 % agreement, 0 disagreements.")

    st.subheader("Are the selected statements necessary?")
    if data["necessity"]:
        st.dataframe(pd.DataFrame(data["necessity"]), hide_index=True, width="stretch")
        st.caption("Each selected statement was removed alone and the oracle re-run (OOD test set, selected GCN). "
                   "Necessary = removing it removes a risk of the policy.")
    else:
        st.info("Results `artifacts/minimality/` not found (thesis, Section 4.14.4).")

    st.subheader("How many layers are needed?")
    if data["depth"]:
        st.dataframe(pd.DataFrame(data["depth"]), hide_index=True, width="stretch",
                     column_config={"OOD F1": st.column_config.NumberColumn(format="%.3f")})
        st.caption("Selected GCN retrained at each depth (seed 7, OOD test set). Four layers detect every family; "
                   "five are needed for exact explanations. Use the depth selector in the sidebar to try it on one account.")


def welcome_page() -> None:
    """Start screen shown until a scenario or an account ID is chosen."""
    st.title("Explainable detection of misconfigured IAM policies")
    st.markdown(
        "This tool analyses the IAM configuration of an AWS account and answers three questions about its "
        "designated policy (**pol-dev**, attached to **role/dev**):"
    )
    a, b, c = st.columns(3)
    a.markdown("#### 1 · Is it risky?\nA graph neural network reads the whole account as a graph "
               "(principals, policies, statements, actions, resources, conditions) and gives a risk probability.")
    b.markdown("#### 2 · Why?\nIts evidence head points to the statements of the policy that make it risky; "
               "the model never sees their names.")
    c.markdown("#### 3 · Is it right?\nAn independent semantic oracle, which applies the IAM evaluation rules, "
               "checks the verdict and shows the chain of permissions behind the risk.")
    st.divider()
    st.markdown(
        "**To start, choose a scenario in the sidebar**, or type the ID of any account of the test data.\n\n"
        "- **Risk scenarios** — one per risk family, including risks that span several policies.\n"
        "- **Safe look-alikes** — accounts that look risky but are safe; *Complete the look-alike* applies the one "
        "edit that makes them risky.\n"
        "- **Held-out scenarios** — a template written after every design choice was frozen, including the "
        "known misses and their diagnosis.\n\n"
        "Then use **Depth** to compare the 2- to 5-layer models, **What if …** to remove statements, and the "
        "tabs to see the explanation, the oracle's reasoning, the graph and the counterfactual tests."
    )
    st.caption("All accounts come from test data never used for training. Nothing is trained in this app; "
               "the models are the frozen Experiment 3 models.")
    with st.expander("Validation of the approach (saved results)"):
        validation_tab()


def main() -> None:
    st.set_page_config(page_title="IAM Graph XAI demo", page_icon="🛡️", layout="wide")
    page = st.container()  # main area, so the start screen is not drawn inside the sidebar

    with st.sidebar:
        presentation = st.toggle("Presentation mode (larger text)", value=False)
        st.header("Account")
        name = st.selectbox("Scenario", list(SCENARIOS), index=None, placeholder="Choose a scenario …",
                            help="OOD: a template never used in training. Held-out: written after every design choice was frozen.")
        custom = st.text_input("…or any account ID", placeholder="e.g. 100000004384 or 200000000562")
        if not custom.strip() and name is None:
            with page:
                if presentation:
                    st.markdown(PRESENTATION_CSS, unsafe_allow_html=True)
                welcome_page()
            st.stop()
        if custom.strip():
            account_id, _kind, note = custom.strip(), "custom", None
            dataset = find_account(account_id)
            if dataset is None:
                st.error(f"Account {account_id} not found in the OOD or held-out data.")
                st.stop()
        else:
            account_id, _kind, dataset, note = SCENARIOS[name]
        original = load_account(dataset, account_id)

        st.header("Model")
        available = [d for d in sorted(MODELS) if (MODELS[d] / "model.pt").exists()]
        depth = st.select_slider("Depth (message-passing layers)", options=available, value=5 if 5 in available else available[-1])
        st.caption(DEPTH_TEXT[depth])
        model, policy_threshold, evidence_threshold = load_model(str(MODELS[depth]))

        labels = {s["id"]: f"S{i:02d}" for i, s in enumerate(demo.statements(original), start=1)}
        reverse = {v: k for k, v in labels.items()}
        base = analyse(model, policy_threshold, evidence_threshold, original)

        st.header("What if …")
        if st.session_state.get("account") != (dataset, account_id):  # new account: reset the what-if controls
            st.session_state["account"] = (dataset, account_id)
            st.session_state["removed"] = []
            st.session_state["complete"] = False
        twin_possible = dataset == "ood" and demo.complete_twin(original) is not None
        complete = st.toggle("Complete the look-alike (one edit)", key="complete", disabled=not twin_possible,
                             help="Only for safe look-alike accounts: apply the single edit that turns them into the risk they imitate.")
        edited, edit_text = demo.complete_twin(original) if (complete and twin_possible) else (original, None)
        before_removal = analyse(model, policy_threshold, evidence_threshold, edited) if edit_text else base
        options = [f"{labels[s['id']]}  {demo.describe(s, 1)}" for s in demo.statements(original)]
        to_select = [o for o in options if reverse[o.split()[0]] in before_removal["selected"]]
        st.button("Remove the selected statements", disabled=not before_removal["selected"], width="stretch",
                  on_click=lambda: st.session_state.update(removed=to_select))
        removed = st.multiselect("Remove statements", options, key="removed")
        st.button("Reset", width="stretch", on_click=lambda: st.session_state.update(removed=[], complete=False))
        st.divider()
        st.caption(f"Model: GCN, {depth} layers, Experiment 3, seed 7 (`{MODELS[depth].relative_to(demo.ROOT)}`). "
                   f"Alert threshold {policy_threshold:.3f} and evidence threshold {evidence_threshold:.3f}, both fixed on validation.")

    if presentation:
        st.markdown(PRESENTATION_CSS, unsafe_allow_html=True)

    account = edited
    edits = [edit_text] if edit_text else []
    removed_ids = {reverse[o.split()[0]] for o in removed}
    if removed_ids:
        from explain import _remove_statements

        account = _remove_statements(account, removed_ids)
        edits.append("removed " + ", ".join(sorted(labels[s] for s in removed_ids)))
    result = analyse(model, policy_threshold, evidence_threshold, account) if edits else base
    current_labels = {sid: lab for sid, lab in labels.items() if sid not in removed_ids}

    st.title("Explainable detection of misconfigured IAM policies")
    st.markdown(
        f"Account **{account_id}** · designated policy **pol-dev** of **role/dev** · {len(labels)} statements "
        f"· {DATASET_TEXT[dataset]}"
        + (f"  \n**Edited:** {'; '.join(edits)}" if edits else "")
    )
    if note and not edits:
        (st.warning if note.startswith("Known miss") else st.info)(note)
    choices = original["metadata"].get("structure_choices", {})
    lookalike = next((text for key, text in demo.LOOKALIKE_TEXT.items() if choices.get(key)), None)
    if dataset == "ood" and lookalike and not base["findings"] and not edit_text:
        st.info(f"**Safe look-alike:** {lookalike}. Use *Complete the look-alike* in the sidebar to apply the one edit that makes it risky.")

    c1, c2, c3 = st.columns(3)
    delta = f"{result['probability'] - base['probability']:+.3f} vs original" if edits else None
    c1.metric("Model risk probability", f"{result['probability']:.3f}", delta=delta, delta_color="inverse")
    verdict_badge(c1, "Model", result["alert"], "🚨 ALERT", "✅ SAFE")
    families = [f["family"] for f in result["findings"]]
    c2.metric("Oracle findings", len(families))
    verdict_badge(c2, "Oracle (AWS IAM rules, independent of the model)", bool(families), "⚠️ RISKY", "✅ SAFE")
    c2.caption(", ".join(demo.FAMILY_TEXT[f] for f in families) if families else "no reachable risk")
    agree = bool(families) == result["alert"]
    c3.metric("Statements selected", len(result["selected"]))
    c3.caption("Model vs oracle")
    c3.markdown(
        f'<div style="background:{"#5b5b57" if agree else "#d9822b"};color:white;border-radius:10px;padding:0.55rem 0.9rem;'
        f'font-size:1.7rem;font-weight:700;display:inline-block">{"✔ agree" if agree else "✖ disagree"}</div>',
        unsafe_allow_html=True,
    )

    tab_explain, tab_oracle, tab_graph, tab_test, tab_policy, tab_valid = st.tabs(
        ["Explanation", "Why (oracle)", "Graph", "Test the explanation", "Whole policy", "Validation"]
    )
    with tab_explain:
        st.caption("Statements of pol-dev ranked by the evidence head. Statement IDs are hidden: the model only sees actions, resources, conditions and links.")
        rows = []
        for sid in sorted(current_labels, key=lambda s: -result["evidence"][s]):
            _, statement = demo.find_statement(account, sid)
            rows.append({
                "": "◀ selected" if sid in result["selected"] else "",
                "Statement": current_labels[sid],
                "Evidence": result["evidence"][sid],
                "Effect": statement["effect"],
                "Actions": ", ".join(statement["actions"][:3]) + (" …" if len(statement["actions"]) > 3 else ""),
                "Target": ", ".join(demo._short_arn(r) for r in statement.get("resources", [])),
                "Condition": ", ".join(f"{k}={v}" for k, v in sorted((statement.get("condition") or {}).items())) or "none",
            })
        st.dataframe(
            pd.DataFrame(rows).head(8), hide_index=True, width="stretch",
            column_config={"Evidence": st.column_config.ProgressColumn("Evidence", min_value=0.0, max_value=1.0, format="%.3f")},
        )
    with tab_oracle:
        if not result["findings"]:
            st.success("No reachable risk: the policy is safe under the IAM rules.")
        for finding in result["findings"]:
            title = demo.FAMILY_TEXT[finding["family"]]
            st.subheader(title[0].upper() + title[1:])
            for line in demo._witness_lines(account, finding, current_labels):
                st.markdown(("**" + line.strip() + "**") if line.strip().startswith("→") else "- " + line.lstrip("0123456789. "))
    with tab_graph:
        st.caption("The part of the account graph behind the decision: the policy, the selected statements (red outline) and what they reach, including trust policies of other roles.")
        st.pyplot(explanation_graph(account, result, current_labels, scale=1.35 if presentation else 1.0), width="stretch")
    with tab_test:
        if result["alert"] and not result["selected"]:
            st.warning("The model raises an alert but selects no statement: the explanation is empty. "
                       "With fewer than five layers this happens for PassRole + Lambda (thesis, Section 4.14.2).")
        elif not result["selected"]:
            st.info("No alert, so there is no explanation to test. Try a look-alike with 'Complete the look-alike'.")
        else:
            from explain import _remove_statements

            st.markdown("**1 · Remove the whole explanation, or the same number of random statements**")
            others = [s for s in current_labels if s not in result["selected"]]
            random_ids = random.Random(0).sample(others, k=min(len(result["selected"]), len(others)))
            p_sel, _ = demo.score(model, _remove_statements(account, set(result["selected"])))
            p_rand, _ = demo.score(model, _remove_statements(account, set(random_ids)))
            oracle_sel = demo.oracle(_remove_statements(account, set(result["selected"])))
            a, b = st.columns(2)
            a.metric(f"Remove the selected ({', '.join(sorted(current_labels[s] for s in result['selected']))})", f"{p_sel:.3f}",
                     delta=f"{p_sel - result['probability']:+.3f}", delta_color="inverse")
            a.markdown(("Alert gone" if p_sel < policy_threshold else "Still an alert") + " · oracle: " + ("safe" if not oracle_sel else "still risky"))
            b.metric(f"Remove random others ({', '.join(sorted(current_labels[s] for s in random_ids))})", f"{p_rand:.3f}",
                     delta=f"{p_rand - result['probability']:+.3f}", delta_color="inverse")
            b.markdown("Still an alert" if p_rand >= policy_threshold else "Alert gone")
            st.caption("If the explanation is what the model relies on, removing it removes the alert, and removing unrelated statements does not.")

            st.markdown("**2 · Is each selected statement necessary? Remove them one at a time**")
            rows = necessity_rows(model, policy_threshold, account, result, current_labels)
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            necessary = sum(r["Necessary (oracle)"] == "yes" for r in rows)
            st.caption(f"{necessary} of {len(rows)} selected statements are necessary: removing any one of them removes a risk "
                       "according to the oracle, so the explanation contains no superfluous statement. For a risk that needs "
                       "several permissions together, removing any single one is enough. The last column shows whether the "
                       "model's alert disappears too: \"still raised\" means the model does not rely on that statement "
                       "(for example lambda:CreateFunction, present in every training policy; thesis, Section 4.14.4).")
    with tab_policy:
        st.dataframe(
            pd.DataFrame([{"Statement": current_labels[s["id"]], "Description": demo.describe(s, 4)} for s in demo.statements(account)]),
            hide_index=True, width="stretch", height=600,
        )
    with tab_valid:
        validation_tab()


if __name__ == "__main__":
    main()
