import streamlit as st
import tiktoken
import pandas as pd
import altair as alt

# Pricing per 1M tokens as of 2025-09
PRICING = {
    "gpt-4.1": {"input": 2.00, "output": 8.00, "context": 128_000},
    "gpt-4o-mini": {"input": 0.15, "output": 0.06, "context": 128_000},
    "gpt-4o": {"input": 2.50, "output": 10.00, "context": 128_000},
    "gpt-4-turbo": {"input": 3.00, "output": 6.00, "context": 128_000},
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50, "context": 16_384},
}

st.title("💰 Token Cost Calculator")
st.write("Upload a text file or paste your text below to estimate the token usage and cost for different GPT models.")

# File uploader
uploaded_file = st.file_uploader("Upload a text file", type=[
                                 "txt", "md", "py", "csv"])

# Input text area
text = st.text_area("Or, enter text here:", height=200)

if st.button("Compare Across GPT Models"):
    if uploaded_file is not None:
        # Read content from the uploaded file
        text_to_process = uploaded_file.read().decode("utf-8")
    else:
        # Use text from the text area
        text_to_process = text

    if not text_to_process.strip():
        st.warning("Please enter some text or upload a file.")
    else:
        results = []
        for model_name, pricing in PRICING.items():
            try:
                # Encode tokens
                enc = tiktoken.encoding_for_model(model_name)
                tokens = enc.encode(text_to_process)
                num_tokens = len(tokens)

                # Cost calculation
                input_cost = (num_tokens / 1_000_000) * pricing["input"]
                output_cost = (num_tokens / 1_000_000) * pricing["output"]

                fits_context = num_tokens <= pricing["context"]

                results.append({
                    "Model": model_name,
                    "Tokens": num_tokens,
                    "Input Cost ($)": input_cost,
                    "Output Cost ($)": output_cost,
                    "Context Window": pricing["context"],
                    "Fits Context?": "✅ Yes" if fits_context else "⚠️ No"
                })
            except Exception as e:
                results.append({
                    "Model": model_name,
                    "Tokens": None,
                    "Input Cost ($)": None,
                    "Output Cost ($)": None,
                    "Context Window": "-",
                    "Fits Context?": str(e)
                })

        df = pd.DataFrame(results)

        st.subheader("📊 GPT Model Comparison")
        st.dataframe(df)

        # Prepare data for grouped bar chart
        cost_df = df.melt(
            id_vars=["Model"],
            value_vars=["Input Cost ($)", "Output Cost ($)"],
            var_name="Cost Type",
            value_name="Cost (USD)"
        )

        # Grouped bar chart (side by side bars per model)
        chart = (
            alt.Chart(cost_df)
            .mark_bar(cornerRadius=4)
            .encode(
                x=alt.X("Model:N", title="Model"),
                y=alt.Y("Cost (USD):Q", title="Estimated Cost"),
                color=alt.Color("Cost Type", scale=alt.Scale(scheme="teals")),
                xOffset="Cost Type",
                tooltip=["Model", "Cost Type", "Cost (USD)"]
            )
            .properties(width=2000, height=400)
        )
        st.altair_chart(chart, use_container_width=True)
