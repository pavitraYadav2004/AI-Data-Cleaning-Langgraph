import pandas as pd
from typing import TypedDict, Any, List
from langgraph.graph import StateGraph

# -------------------------
# Graph State
# -------------------------
class DataState(TypedDict):
    raw_data: Any
    profiled_data: Any
    retrieved_rules: List[str]
    suggested_rules: List[str]
    cleaned_data: Any
    validation_report: Any
    ai_explanation: str

# -------------------------
# Node 1 — Load Data
# -------------------------
def load_data(state: DataState):
    df = pd.read_csv("sample_data.csv")
    print("\n✅ Data Loaded")
    print(df)
    return {"raw_data": df}

# -------------------------
# Node 2 — Schema Profiling
# -------------------------
def schema_profiling(state: DataState):
    df = state["raw_data"]
    profile = {
        "columns": df.columns.tolist(),
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
    }
    print("\n🔍 Profiling Complete")
    print(profile)
    return {"profiled_data": profile}

# -------------------------
# Node 3 — Embedding Lookup (dummy)
# -------------------------
def embedding_lookup(state: DataState):
    historical_rules = [
        "Age must be numeric",
        "Salary cannot be negative",
        "Name cannot be blank",
    ]
    print("\n🧠 Retrieved Historical Rules (dummy)")
    return {"retrieved_rules": historical_rules}

# -------------------------
# Node 4 — Rule Suggestion (dummy)
# -------------------------
def rule_suggestion_agent(state: DataState):
    rules = state.get("retrieved_rules", [])
    print("\n📜 Suggested Rules (dummy)")
    return {"suggested_rules": rules}

# -------------------------
# Node 5 — Cleaning Logic
# -------------------------
def cleaning_logic(state: DataState):
    df = state["raw_data"].copy()
    df["name"] = df["name"].fillna("UNKNOWN")
    df["age"] = pd.to_numeric(df["age"], errors="coerce")
    df["salary"] = df["salary"].fillna(0)
    df.loc[df["salary"] < 0, "salary"] = 0
    print("\n🧹 Data Cleaned")
    print(df)
    return {"cleaned_data": df}

# -------------------------
# Node 6 — Validation
# -------------------------
def validation_agent(state: DataState):
    df = state["cleaned_data"]
    issues = []
    if df["age"].isnull().any():
        issues.append("Age has nulls")
    if (df["salary"] < 0).any():
        issues.append("Negative salary exists")
    report = {"status": "PASS" if not issues else "FAIL", "issues": issues}
    print("\n✅ Validation Report")
    print(report)
    return {"validation_report": report}

# -------------------------
# Node 7 — AI Explanation (dummy)
# -------------------------
def ai_reasoning(state: DataState):
    explanation = "Data had missing names, non-numeric ages, and negative salaries. Cleaning applied default fixes."
    print("\n🤖 AI Explanation (dummy)\n")
    print(explanation)
    return {"ai_explanation": explanation}

# -------------------------
# Build Graph
# -------------------------
graph = StateGraph(DataState)
graph.add_node("load_data", load_data)
graph.add_node("schema_profiling", schema_profiling)
graph.add_node("embedding_lookup", embedding_lookup)
graph.add_node("rule_suggestion", rule_suggestion_agent)
graph.add_node("cleaning_logic", cleaning_logic)
graph.add_node("validation", validation_agent)
graph.add_node("ai_reasoning", ai_reasoning)

graph.set_entry_point("load_data")

graph.add_edge("load_data", "schema_profiling")
graph.add_edge("schema_profiling", "embedding_lookup")
graph.add_edge("embedding_lookup", "rule_suggestion")
graph.add_edge("rule_suggestion", "cleaning_logic")
graph.add_edge("cleaning_logic", "validation")
graph.add_edge("validation", "ai_reasoning")

app = graph.compile()

# -------------------------
# Run
# -------------------------
if __name__ == "__main__":
    result = app.invoke({})
    print("\n🎯 FINAL OUTPUT STATE")
    print(result)