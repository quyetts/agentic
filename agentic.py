from dotenv import load_dotenv
import os

import json
from pydantic import BaseModel
from ollama import Client

load_dotenv()

OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"))

def ask_llm(prompt: str, model: str = OLLAMA_MODEL):
    response = client.chat(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.3},
    )
    return response.message.content


# Test với câu hỏi về tài chính
# result = ask_llm("Tôi chỉ chi 5 triệu đồng/tháng cho ăn uống. Điều này có hợp lý không?")
# print(result)

# Augmented LLM: Multi-step Reasoning
def analyze_multistep(expense: str, income: int):
    # Step 1: Extract info
    extract = ask_llm(
        f"Extract từ '{expense}' ra JSON: item, total_cost, monthly_payment"
    )

    # Step 2: Analyze
    analysis = ask_llm(
        f"Phân tích: {extract}, Thu nhập: {income}. Risk level?"
    )

    # Step 3: Recommend
    advice = ask_llm(
        f"Dựa trên {analysis}, nên mua không? Đề xuất?"
    )

    return advice


# Test
# analyze_multistep("iPhone 15 giá 24tr, trả góp 12 tháng", 15_000_000)

# NÂNG CẤP #2: Self-Improvement qua Reflection
def analyze_with_reflection(question: str, max_rounds: int = 2):
    answer = ask_llm(question)

    for round in range(max_rounds):
        print(f"\n Round {round+1}")
        print(f"Answer: {answer[:100]}...")

        # Judge
        judge = ask_llm(f"Đánh giá '{answer}'. Thiếu gì? Nếu OK -> 'APPROVED'")
        print(f"Judge: {judge[:100]}...")

        if "APPROVED" in judge.upper():
            break

        # Improve
        answer = ask_llm(f"Sửa '{answer}' dựa trên: {judge}")

    return answer


# Test
# analyze_with_reflection("Tôi 25 tuổi, lương 15tr. Nên tiết kiệm thế nào?")

# Multiple Models - Different Perspectives
def multi_agent_analysis(question: str):
    agents = {
        "Practical": "practical advisor",
        "Strategic": "long-term strategist",
        "Risk": "risk manager",
    }

    answers = {}
    for name, role in agents.items():
        prompt = f"As {role}, analyze: {question}"
        answers[name] = ask_llm(prompt)

    return answers


# Test
# answers = multi_agent_analysis("28 tuổi, 25tr/tháng. Thuê nhà hay mua nhà?")
# for name, ans in answers.items():
#     print(f"\n{name}: {ans[:150]}...")


# evaluate agent (LLM-as-a-evaluator) - judge pattern + structure output
class JudgeDecision(BaseModel):
    winner: str
    reasoning: str
    final_advice: str


def judge_answers(question: str, answers: dict):
    formatted = "\n".join(f"{k}: {v}" for k, v in answers.items())

    prompt = f"""
Question: {question}
Answers: {formatted}

Chọn best answer, explain why, give final advice.
JSON format: {{"winner": "", "reasoning": "", "final_advice": ""}}
"""

    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=JudgeDecision.model_json_schema(),
    )

    return JudgeDecision.model_validate_json(response.message.content)


# Test
# decision = judge_answers("Thuê hay mua nhà?", answers)
# print(f"Winner: {decision.winner}")
# print(f"Advice: {decision.final_advice}")

# read dataset
import pandas as pd

df = pd.read_excel("bank.xlsx", sheet_name=0)
df.head()

# Data preprocessing
# drop zero withdrawals
df = df[df["Withdrawal Amount"] != 0]

# rename
df = df.rename(
    columns={
        "Date": "date",
        "Name/Description": "name",
        "Withdrawal Amount": "amount",
        "Catogory": "raw_category",
    }
)

# date handling
df["date"] = pd.to_datetime(df["date"], errors="coerce")
df["month"] = df["date"].dt.month
df["year"] = df["date"].dt.year

df = df.dropna()

print(f"{len(df)} transactions loaded")
print(f"Total spent: {df['amount'].sum():,.0f}")

freq = df.groupby("name").size()
df["expense_type"] = df["name"].map(lambda x: "fixed" if freq[x] > 1 else "variable")

df["expense_type"].value_counts()  # fix: tiền lặp lại, variable: chi linh tinh

# category
import re

df["expense_category"] = "other"

rent = ["Kim Sa-mok", "NGUYEN NGO", "Heo Gil-haeng"]
utilities = ["KEPCO"]  # Korea Electric Power Corporation
phone = ["LGU+", "KT"]
donation = ["Sponsorship", "Donation"]
food_keys = ["Sundae Soup", "Yogiyo", "KFC", "Kalguksu", "Hangover Soup", "Chicken"]
cafe_keys = ["Starbucks", "Twosome", "Gong Cha", "Palgong Tea", "Cafe", "Coffee"]

df.loc[df["name"].str.contains("|".join(rent), na=False), "expense_category"] = "rent"
df.loc[df["name"].str.contains("|".join(utilities), na=False), "expense_category"] = "utilities"
df.loc[df["name"].str.contains("|".join(phone), na=False), "expense_category"] = "phone"
df.loc[df["name"].str.contains("|".join(donation), na=False), "expense_category"] = "donation"
df.loc[df["name"].str.contains("|".join(food_keys), na=False), "expense_category"] = "food"
df.loc[df["name"].str.contains("|".join(cafe_keys), na=False), "expense_category"] = "cafe"

# payment method
df["payment_method"] = "unknown"
df.loc[df["raw_category"].str.contains("Cash", case=False, na=False), "payment_method"] = "cash"
df.loc[df["raw_category"].str.contains("Debit Card", case=False, na=False), "payment_method"] = "debit_card"

# merchant type
df["merchant_type"] = "other"
df.loc[df["expense_category"] == "cafe", "merchant_type"] = "cafe"
df.loc[df["expense_category"] == "food", "merchant_type"] = "restaurant"
df.loc[df["expense_category"] == "utilities", "merchant_type"] = "utility"
df.loc[df["expense_category"] == "rent", "merchant_type"] = "housing"

df.head()

# Monthly budget
BUDGETS = {
    "rent": 600_000,
    "utilities": 150_000,
    "phone": 80_000,
    "food": 700_000,
    "cafe": 200_000,
    "donation": 100_000,
    "other": 300_000,
}

def calculate_budget_status(category: str, year: int, month: int):
    data = df[
        (df["expense_category"] == category)
        & (df["year"] == year)
        & (df["month"] == month)
    ]

    spent = int(data["amount"].sum())
    budget = BUDGETS.get(category, 0)
    remaining = budget - spent
    pct = round(spent / budget * 100, 1) if budget > 0 else 0
    status = "OVER" if remaining < 0 else "WARNING" if pct > 80 else "OK"

    return {
        "category": category,
        "spent": spent,
        "budget": budget,
        "remaining": remaining,
        "percentage": pct,
        "status": status,
    }


# test
# calculate_budget_status("food", 2024, 11)

# get top expense (KRW)
def get_top_expenses(category: str, year: int, month: int, top_n: int = 5):
    top = df[
        (df["expense_category"] == category)
        & (df["year"] == year)
        & (df["month"] == month)
    ].nlargest(top_n, "amount")

    return top[["date", "name", "amount"]].to_dict("records")


get_top_expenses("food", 2024, 11)

# Email notification
import os
import requests

RESEND_API_KEY = os.getenv("RESEND_API_KEY")
EMAIL_FROM = os.getenv("EMAIL_FROM", "onboarding@resend.dev")
EMAIL_TO = os.getenv("EMAIL_TO")


def send_email(
    subject: str,
    message: str,
    priority: str = "normal",
    category: str | None = None,
):
    if not RESEND_API_KEY or not EMAIL_TO:
        return {"status": "skipped", "reason": "resend not configured"}

    priority_subjects = {
        "low": "Finance Info",
        "normal": "Monthly Update",
        "high": "Budget Warning",
        "urgent": "Budget Exceeded",
    }

    category_html = (
        f"<p><strong>Category:</strong> {category}</p>" if category else ""
    )
    payload = {
        "from": EMAIL_FROM,
        "to": [EMAIL_TO],
        "subject": priority_subjects.get(priority, subject),
        "html": f"{category_html}<p>{message}</p>",
    }

    headers = {
        "Authorization": f"Bearer {RESEND_API_KEY}",
        "Content-Type": "application/json",
    }

    response = requests.post(
        "https://api.resend.com/emails",
        json=payload,
        headers=headers,
    )

    if response.status_code >= 400:
        # print("Resend status:", response.status_code)
        # print("Resend body:", response.text)
        return {"status": "error", "error": response.text}
    return {"status": "sent", "to": EMAIL_TO}

    
# --> TOOL SCHEMAS
tools = [
    {
        "type": "function",
        "function": {
            "name": "calculate_budget_status",
            "description": "Check budget status by category/month (KRW)",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "year": {"type": "integer"},
                    "month": {"type": "integer"},
                },
                "required": ["category", "year", "month"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_top_expenses",
            "description": "Top expenses for category/month",
            "parameters": {
                "type": "object",
                "properties": {
                    "category": {"type": "string"},
                    "year": {"type": "integer"},
                    "month": {"type": "integer"},
                    "top_n": {"type": "integer", "default": 5},
                },
                "required": ["category", "year", "month"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "send_email",
            "description": "Send budget alert email",
            "parameters": {
                "type": "object",
                "properties": {
                    "subject": {"type": "string"},
                    "message": {"type": "string"},
                    "category": {"type": "string"},
                    "priority": {
                        "type": "string",
                        "enum": ["low", "normal", "high", "urgent"],
                    },
                },
                "required": ["subject", "message"],
            },
        },
    },
]

TOOL_MAP = {
    "calculate_budget_status": calculate_budget_status,
    "get_top_expenses": get_top_expenses,
    "send_email": send_email,
}

print(f"{len(tools)} tools ready")

import json

def finance_agent(question: str, max_iter: int = 8):
    messages = [
        {
            "role": "system",
            "content": "You are a personal finance assistant. Use tools only with real data.",
        }
    ]
    messages.append({"role": "user", "content": question})

    for _ in range(max_iter):
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=tools,
        )

        message = response.message

        if not message.tool_calls:
            return message.content

        messages.append(message)

        for call in message.tool_calls:
            name = call.function.name
            args = call.function.arguments

            print(f"{name}({args})")
            result = TOOL_MAP[name](**args)

            messages.append(
                {
                    "role": "tool",
                    "tool_name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return "Agent stopped (max iterations)"

# Test
# finance_agent(
#     "Phân tích other tháng 9 năm 2024. Nếu vượt 80% thì gửi email cảnh báo."
# )

# Evaluator (finance-aware)
from pydantic import BaseModel


class Evaluation(BaseModel):
    is_acceptable: bool
    has_numbers: bool
    has_actions: bool
    feedback: str


def evaluate_advice(question: str, advice: str):
    prompt = f"""
Q: {question}
A: {advice}

Evaluate for personal finance advice.
Return JSON with:
- is_acceptable
- has_numbers (₩, %, months)
- has_actions (clear next steps)
- feedback
"""

    response = client.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        format=Evaluation.model_json_schema(),
    )

    return Evaluation.model_validate_json(response.message.content)

# retry loop (no hallucination)
def finance_agent_retry(question: str, max_attempts: int = 3):
    for attempt in range(max_attempts):
        print(f"\n Attempt {attempt + 1}")

        advice = finance_agent(question)
        eval = evaluate_advice(question, advice)

        if eval.is_acceptable and eval.has_numbers and eval.has_actions:
            print(" PASSED")
            return advice

        print(f" {eval.feedback}")
        question += f"\n[IMPROVE]: {eval.feedback}"

    return "Failed after retries"

# state management
class State:
    def __init__(self):
        self.tasks = []
        self.completed = []

    def add_task(self, desc: str):
        self.tasks.append({"id": len(self.tasks), "desc": desc, "done": False})
        return f"Added {len(self.tasks)-1}"

    def complete_task(self, task_id: int):
        if task_id < len(self.tasks):
            self.tasks[task_id]["done"] = True
            self.completed.append(self.tasks[task_id])
            return "Done"
        return "Invalid"

    def status(self):
        pending = [t for t in self.tasks if not t["done"]]
        return {"pending": len(pending), "completed": len(self.completed)}


state = State()


# Add task tools
def add_task(description: str):
    return state.add_task(description)


def complete_task(task_id: int):
    return state.complete_task(task_id)


def task_status():
    return state.status()


# Autonomous Agent (real execution)
# Add task tools to schema
task_tools = [
    {
        "type": "function",
        "function": {
            "name": "add_task",
            "description": "Thêm task vào plan",
            "parameters": {
                "type": "object",
                "properties": {"description": {"type": "string"}},
                "required": ["description"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "complete_task",
            "description": "Đánh dấu task done",
            "parameters": {
                "type": "object",
                "properties": {"task_id": {"type": "integer"}},
                "required": ["task_id"],
            },
        },
    },
]

all_tools = tools + task_tools
all_tool_map = {**TOOL_MAP, "add_task": add_task, "complete_task": complete_task}


def autonomous_agent(goal: str, max_iter: int = 12):
    messages = [
        {
            "role": "system",
            "content": """
You are an autonomous personal finance agent.

You already have access to:
- Transaction data dataframe (df)
- Budget configuration (BUDGETS)
- Expense categories
- Year and month information inside the data

DO NOT ask the user for missing information.
Your job is to:
- Analyze all available data
- Identify categories exceeding budget
- Send email alerts ONLY when status is WARNING or OVER
- Act autonomously without clarification questions
""",
        }
    ]
    messages.append({"role": "user", "content": goal})

    for _ in range(max_iter):
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=all_tools,
        )

        message = response.message

        if not message.tool_calls:
            return message.content

        messages.append(message)

        for call in message.tool_calls:
            name = call.function.name
            args = call.function.arguments

            print(f" {name}({args})")
            result = all_tool_map[name](**args)

            messages.append(
                {
                    "role": "tool",
                    "tool_name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return "Autonomous loop ended"

# test
# report = autonomous_agent(
#     "Phân tích chi tiêu, tìm categories vượt budget, gửi email alerts"
# )
# print(f"\n {report}")

import gradio as gr


def chatbot(message, history):
    messages = []
    for u, a in history:
        messages.append({"role": "user", "content": u})
        messages.append({"role": "assistant", "content": a})

    messages.append({"role": "user", "content": message})

    for _ in range(5):
        response = client.chat(
            model=OLLAMA_MODEL,
            messages=messages,
            tools=tools,
        )

        assistant_message = response.message

        if not assistant_message.tool_calls:
            return assistant_message.content

        messages.append(assistant_message)

        for call in assistant_message.tool_calls:
            name = call.function.name
            result = TOOL_MAP[name](**call.function.arguments)
            messages.append(
                {
                    "role": "tool",
                    "tool_name": name,
                    "content": json.dumps(result, ensure_ascii=False),
                }
            )

    return "Timeout"


demo = gr.ChatInterface(
    fn=chatbot,
    title="💰 Personal Finance Agent (KRW)",
    chatbot=gr.Chatbot(
        label="Chatbot",
        height=520,
    ),
    textbox=gr.Textbox(
        placeholder="Nhập câu hỏi về chi tiêu...",
    ),
    examples=[
        "Food tháng 9 năm 2024 chi bao nhiêu?",
        "Category nào vượt budget tháng 9 năm 2024?",
        "Gửi email cảnh báo nếu có category vượt budget",
    ],
)

demo.launch()