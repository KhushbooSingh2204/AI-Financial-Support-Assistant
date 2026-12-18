
import streamlit as st
import os
import re
import ast
import operator
import math

from pathlib import Path

from rag import (
    load_vector_database,
    create_retriever,
    retrieve_financial_information
)

from langchain_google_genai import ChatGoogleGenerativeAI


# ==========================================================
# 1. STREAMLIT PAGE CONFIGURATION
# ==========================================================

st.set_page_config(
    page_title="AI Financial Support Assistant",
    page_icon="💰",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 2rem;
}

h1 {
    color: #17365D;
    font-weight: 700;
}

.stChatMessage {
    border-radius: 12px;
    padding: 12px;
}

[data-testid="stSidebar"] {
    background-color: #eef2f7;
}
</style>
""", unsafe_allow_html=True)


# ==========================================================
# 2. APPLICATION HEADER
# ==========================================================

st.title("💰 AI Financial Support Assistant")

st.markdown(
    "Your intelligent assistant for understanding "
    "**debt management, credit concepts, and financial calculations.**"
)

st.caption(
    "An AI-powered assistant for debt, credit and financial calculations."
)

st.divider()


# ==========================================================
# 3. CHAT HISTORY INITIALIZATION
# ==========================================================

if "messages" not in st.session_state:
    st.session_state.messages = []


# ==========================================================
# 4. API KEY CONFIGURATION
# ==========================================================

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

# Optional Streamlit secrets fallback
if not GOOGLE_API_KEY:
    try:
        GOOGLE_API_KEY = st.secrets["GOOGLE_API_KEY"]
    except Exception:
        GOOGLE_API_KEY = None


if not GOOGLE_API_KEY:
    st.error(
        "Google API key not found. "
        "Please configure GOOGLE_API_KEY before running the application."
    )
    st.stop()


# ==========================================================
# 5. RESPONSE TEXT EXTRACTION
# ==========================================================

def extract_text(response):

    content = response.content

    if isinstance(content, str):
        return content.strip()

    if isinstance(content, list):

        text_parts = []

        for item in content:

            if isinstance(item, str):
                text_parts.append(item)

            elif isinstance(item, dict):

                if "text" in item:
                    text_parts.append(item["text"])

        return "\n".join(text_parts).strip()

    return str(content).strip()


# ==========================================================
# 6. DTI CALCULATOR TOOL
# ==========================================================

def calculate_dti(question):

    income_labels = [
        "gross monthly income",
        "monthly income",
        "income",
        "salary",
        "earnings"
    ]

    debt_labels = [
        "monthly debt payments",
        "debt payments",
        "loan payments",
        "monthly debt",
        "debt"
    ]

    number_pattern = (
        r"(?:₹\s*|rs\.?\s*|inr\s*)?"
        r"(\d[\d,]*(?:\.\d+)?)"
    )

    def extract_values(labels):

        values = []

        for label in sorted(labels, key=len, reverse=True):

            # Example: income is 50000
            after_label = (
                rf"\b{re.escape(label)}\b"
                rf"\s*(?:(?:is|are|of)\s*|[:=]\s*)?"
                rf"{number_pattern}"
            )

            # Example: 50000 income
            before_label = (
                rf"{number_pattern}"
                rf"\s*(?:per month\s*)?"
                rf"\b{re.escape(label)}\b"
            )

            for pattern in [after_label, before_label]:

                matches = re.findall(
                    pattern,
                    question,
                    re.IGNORECASE
                )

                for value in matches:

                    amount = float(value.replace(",", ""))

                    if amount not in values:
                        values.append(amount)

        return values

    # Extract income and debt values

    incomes = extract_values(income_labels)
    debts = extract_values(debt_labels)

    # Validate income

    if len(incomes) == 0:
        return "Please provide your monthly income."

    if len(incomes) > 1:
        return (
            "I found multiple income values. "
            "Please provide only one gross monthly income."
        )

    # Validate debt

    if len(debts) == 0:
        return "Please provide your monthly debt payments."

    if len(debts) > 1:
        return (
            "I found multiple debt values. "
            "Please provide one total monthly debt payment amount."
        )

    income = incomes[0]
    debt = debts[0]

    if income <= 0:
        return "Monthly income must be greater than zero."

    if debt < 0:
        return "Monthly debt payments cannot be negative."

    # Calculate DTI

    ratio = (debt / income) * 100

    # Educational interpretation

    if ratio < 20:
        interpretation = (
            "Your debt payments are relatively low compared "
            "with your gross monthly income."
        )

    elif ratio < 36:
        interpretation = (
            "Your debt payments are below 36% of your "
            "gross monthly income."
        )

    elif ratio <= 43:
        interpretation = (
            "Your debt-to-income ratio is higher. "
            "Review your monthly obligations."
        )

    else:
        interpretation = (
            "Your debt-to-income ratio is high. "
            "Consider reviewing your debt obligations."
        )

    return f"""
### DTI Calculation Report

**Monthly Income:** ₹{income:,.2f}

**Monthly Debt Payments:** ₹{debt:,.2f}

---

**DTI Ratio: {ratio:.2f}%**

**Formula:**

(Monthly Debt Payments / Gross Monthly Income) × 100

**Calculation:**

({debt:,.2f} / {income:,.2f}) × 100

**Interpretation:**

{interpretation}

*Note: This is an educational interpretation, not a lending eligibility decision.*
"""


# ==========================================================
# 7. GENERAL MATHEMATICAL CALCULATOR TOOL
# ==========================================================

def calculate_expression(expression):

    allowed_operators = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos
    }

    def evaluate(node):

        if isinstance(node, ast.Constant):

            if type(node.value) not in (int, float):
                raise ValueError("Only numbers are allowed.")

            return node.value

        elif isinstance(node, ast.BinOp):

            if type(node.op) not in allowed_operators:
                raise ValueError("Unsupported operator.")

            left = evaluate(node.left)
            right = evaluate(node.right)

            if isinstance(node.op, ast.Pow):

                if abs(right) > 10:
                    raise ValueError("Exponent is too large.")

            result = allowed_operators[type(node.op)](
                left,
                right
            )

            if abs(result) > 1e100:
                raise ValueError("Result is too large.")

            return result

        elif isinstance(node, ast.UnaryOp):

            if type(node.op) not in allowed_operators:
                raise ValueError("Unsupported operator.")

            return allowed_operators[type(node.op)](
                evaluate(node.operand)
            )

        else:
            raise ValueError("Invalid mathematical expression.")

    try:

        if len(expression) > 200:
            return "Expression is too long."

        tree = ast.parse(expression, mode="eval")

        result = evaluate(tree.body)

        if not math.isfinite(float(result)):
            return "The calculation produced an invalid result."

        return f"""
### Calculation Result

**Expression:** {expression}

**Result:** {result}
"""

    except ZeroDivisionError:
        return "Cannot divide by zero."

    except Exception:
        return "Invalid mathematical expression."


# ==========================================================
# 8. DOCUMENT SEARCH TOOL
# ==========================================================

def document_search(question, retriever):

    context, retrieved_documents = retrieve_financial_information(
        question,
        retriever
    )

    formatted_context = ""

    for doc in retrieved_documents:

        source = Path(
            doc.metadata.get("source", "PDF")
        ).name

        page = doc.metadata.get("page", 0) + 1

        formatted_context += f"""
Source: {source}

Page: {page}

Content:
{doc.page_content}

----------------------------------------
"""

    return formatted_context, retrieved_documents


# ==========================================================
# 9. AI AGENT - TOOL SELECTION AND EXECUTION
# ==========================================================

def agent(question, retriever, llm):

    # ------------------------------------------------------
    # STEP 1: AI-BASED TOOL SELECTION
    # ------------------------------------------------------

    router_prompt = f"""
You are an intelligent financial assistant tool-selection agent.

Your job is to identify which tool or combination of tools
is required to answer the user's question.

AVAILABLE TOOLS:

1. DOCUMENT

Use this for questions about debt, credit, financial education,
and information contained in the supplied financial PDFs.

2. DTI

Use this when the user wants to calculate a debt-to-income ratio
using monthly income and monthly debt payments.

3. GENERAL_CALCULATION

Use this for ordinary mathematical calculations such as
addition, subtraction, multiplication, division and percentages.

4. BOTH_DTI

Use this when the user needs both financial document information
and a debt-to-income calculation.

5. BOTH_GENERAL

Use this when the user needs both financial document information
and an ordinary mathematical calculation.

EXAMPLES:

Question: What is a credit score?
Answer: DOCUMENT

Question: Calculate my DTI. My income is 50000 and debt is 15000.
Answer: DTI

Question: What is 250 multiplied by 4?
Answer: GENERAL_CALCULATION

Question: Explain debt management and calculate my DTI.
Answer: BOTH_DTI

Question: Explain credit utilisation and calculate 20 percent of 5000.
Answer: BOTH_GENERAL

IMPORTANT:
- Select only the most appropriate category.
- Do not answer the user's question.
- Return only one category.
- Do not provide explanations.

VALID CATEGORIES:

DOCUMENT
DTI
GENERAL_CALCULATION
BOTH_DTI
BOTH_GENERAL

USER QUESTION:
{question}

YOUR CATEGORY:
"""

    decision_response = llm.invoke(router_prompt)

    decision = extract_text(decision_response).upper()

    # Remove accidental formatting

    decision = decision.replace("```", "").strip()

    # Extract a valid category if Gemini adds extra text

    valid_decisions = [
        "DOCUMENT",
        "DTI",
        "GENERAL_CALCULATION",
        "BOTH_DTI",
        "BOTH_GENERAL"
    ]

    selected_decision = None

    for category in valid_decisions:

        if category in decision.split():
            selected_decision = category
            break

    if selected_decision is None:
        selected_decision = "DOCUMENT"

    decision = selected_decision

    # ------------------------------------------------------
    # STEP 2: INITIALIZE TOOL OUTPUTS
    # ------------------------------------------------------

    context = ""
    calculation = None
    retrieved_documents = []
    answer = ""

    # ------------------------------------------------------
    # STEP 3: EXECUTE DOCUMENT SEARCH TOOL
    # ------------------------------------------------------

    if decision in [
        "DOCUMENT",
        "BOTH_DTI",
        "BOTH_GENERAL"
    ]:

        context, retrieved_documents = document_search(
            question,
            retriever
        )

    # ------------------------------------------------------
    # STEP 4: EXECUTE DTI CALCULATOR
    # ------------------------------------------------------

    if decision in ["DTI", "BOTH_DTI"]:

        calculation = calculate_dti(question)

    # ------------------------------------------------------
    # STEP 5: EXECUTE GENERAL CALCULATOR
    # ------------------------------------------------------

    elif decision in [
        "GENERAL_CALCULATION",
        "BOTH_GENERAL"
    ]:

        expression_prompt = f"""
You are a mathematical expression generator.

Convert the user's mathematical question into a valid
Python mathematical expression.

RULES:

1. Return only the mathematical expression.
2. Use numbers and mathematical operators only.
3. Do not include explanations.
4. Do not invent missing numbers.
5. Do not use Python functions or variables.
6. If the question is ambiguous or missing information,
   return exactly INVALID.
7. Do not use Markdown or code fences.

EXAMPLES:

Question: What is 20 percent of 5000?
Expression: 5000 * 20 / 100

Question: Add 250 and 450.
Expression: 250 + 450

Question: Divide 1000 by 4.
Expression: 1000 / 4

USER QUESTION:
{question}
"""

        expression_response = llm.invoke(expression_prompt)

        expression = extract_text(expression_response)

        # Clean possible Markdown formatting

        expression = expression.replace("```python", "")
        expression = expression.replace("```", "")
        expression = expression.strip()

        if expression.upper() == "INVALID":

            calculation = (
                "Please provide a clear mathematical expression "
                "with the required numbers."
            )

        else:

            calculation = calculate_expression(expression)

    # ------------------------------------------------------
    # STEP 6: FINAL RESPONSE GENERATION
    # IMPORTANT: THIS BLOCK IS OUTSIDE ALL TOOL CONDITIONS
    # ------------------------------------------------------

    final_prompt = f"""
You are an AI Financial Support Assistant.

Your role is to provide clear, simple and helpful
financial education.

IMPORTANT INSTRUCTIONS:

1. Answer the user's actual question.

2. If retrieved financial document context is available,
   use it to answer questions related to the supplied PDFs.

3. Do not invent information or claim that something
   is written in a PDF unless it appears in the retrieved context.

4. If the user asks about information from the supplied PDFs
   and the retrieved context does not contain the answer,
   clearly say that the available documents do not provide
   sufficient information to answer that question.

5. If a calculator result is available, use that result
   in your answer.

6. Explain calculations in simple language.

7. Do not change or recalculate the calculator's result.

8. If the calculator reports missing or invalid information,
   communicate that clearly.

9. If the question is only a general mathematical calculation,
   present the result clearly.

10. This assistant provides financial education,
    not personalized financial advice.

RETRIEVED FINANCIAL DOCUMENT CONTEXT:

{context if context else "No financial document context was retrieved."}

CALCULATOR RESULT:

{calculation if calculation is not None else "No calculator was used."}

USER QUESTION:

{question}

Now generate a clear and helpful response.
"""

    # This runs for EVERY selected tool category

    final_response = llm.invoke(final_prompt)

    answer = extract_text(final_response)

    return answer, decision, retrieved_documents


# ==========================================================
# 10. INITIALIZE DATABASE, RETRIEVER AND GEMINI MODEL
# ==========================================================

try:

    with st.spinner("Loading financial documents and AI models..."):

        db = load_vector_database()

        retriever = create_retriever(db)

        llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            temperature=0,
            google_api_key=GOOGLE_API_KEY
        )

    st.success("AI Financial Assistant is ready!")

except Exception as e:

    st.error(f"System initialization failed: {e}")

    st.stop()


# ==========================================================
# 11. DISPLAY PREVIOUS CHAT MESSAGES
# ==========================================================

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])


# ==========================================================
# 12. STREAMLIT CHAT INTERFACE
# ==========================================================

question = st.chat_input(
    "Ask about debt, credit or calculate your DTI..."
)


if question:

    # Display and save user question

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question
        }
    )

    with st.chat_message("user"):
        st.markdown(question)

    # Generate assistant response

    with st.chat_message("assistant"):

        with st.spinner("AI Agent is thinking..."):

            try:

                answer, selected_tool, sources = agent(
                    question,
                    retriever,
                    llm
                )

                st.markdown(answer)

                st.caption(
                    f"Selected Agent Tool: {selected_tool}"
                )

                # Display retrieved PDF sources

                if sources:

                    with st.expander(
                        "📚 View Retrieved PDF Sources"
                    ):

                        for doc in sources:

                            source = Path(
                                doc.metadata.get(
                                    "source",
                                    "PDF"
                                )
                            ).name

                            page = (
                                doc.metadata.get(
                                    "page",
                                    0
                                ) + 1
                            )

                            st.write(f"**Source:** {source}")

                            st.write(f"**Page:** {page}")

                            st.write(doc.page_content)

                            st.divider()


                # Save assistant response

                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer
                    }
                )

            except Exception as e:

                st.error(
                    f"Something went wrong: {e}"
                )
