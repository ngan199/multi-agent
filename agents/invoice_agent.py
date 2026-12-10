"""
Invoice agent: answers billing questions (invoices, prices, support employee) using SQL tools,
built on LangChain's create_agent.
"""
from langchain.agents import create_agent
from langchain.tools import ToolRuntime, tool
from sqlalchemy import text

from agents.state import SubAgentState
from common.db import engine
from common.llm import llm
from common.memory import checkpointer, in_memory_store

NOT_VERIFIED = ("The customer's identity has not been verified, so no invoice information can be "
                "shown. Ask the customer to verify their account first.")


def _verified_customer_id(runtime: ToolRuntime) -> int | None:
    """
    Return the verified customer's ID from the graph state, or None.

    The ID is set only by the verification step; tools never accept a customer ID from the
    model, so a customer cannot request another customer's data by naming a different ID.
    """
    value = runtime.state.get("customer_id")
    return int(value) if value not in (None, "") else None


def _query(sql: str, **params) -> list[dict]:
    """Run a parameterized query and return the rows as dictionaries."""
    with engine.connect() as conn:
        return [dict(row._mapping) for row in conn.execute(text(sql), params)]


# ---------- tools ----------
@tool
def get_invoices_by_customer_sorted_by_date(runtime: ToolRuntime) -> list[dict] | str:
    """
    Look up all invoices of the verified customer.
    The invoices are sorted in descending order by invoice date, which helps when the customer
    wants to view their most recent/oldest invoice, or invoices within a specific date range.

    Returns:
        list[dict]: the customer's invoices, newest first.
    """
    customer_id = _verified_customer_id(runtime)
    if customer_id is None:
        return NOT_VERIFIED
    return _query("SELECT * FROM Invoice WHERE CustomerId = :cid ORDER BY InvoiceDate DESC",
                  cid=customer_id)


@tool
def get_invoices_sorted_by_unit_price(runtime: ToolRuntime) -> list[dict] | str:
    """
    Use this tool when the customer wants to know the details of one of their invoices based on
    the unit price/cost of the invoice. Looks up all invoice lines of the verified customer,
    sorted by unit price from highest to lowest.

    Returns:
        list[dict]: the customer's invoices with the unit price of each line, highest first.
    """
    customer_id = _verified_customer_id(runtime)
    if customer_id is None:
        return NOT_VERIFIED
    return _query(
        """
        SELECT Invoice.*, InvoiceLine.UnitPrice
        FROM Invoice
        JOIN InvoiceLine ON Invoice.InvoiceId = InvoiceLine.InvoiceId
        WHERE Invoice.CustomerId = :cid
        ORDER BY InvoiceLine.UnitPrice DESC
        """,
        cid=customer_id,
    )


@tool
def get_employee_by_invoice_and_customer(invoice_id: int, runtime: ToolRuntime) -> list[dict] | str:
    """
    Return the support employee associated with one of the verified customer's invoices.

    Args:
        invoice_id (int): The ID of the specific invoice.

    Returns:
        list[dict]: first name, title and email of the employee.
    """
    customer_id = _verified_customer_id(runtime)
    if customer_id is None:
        return NOT_VERIFIED
    employee_info = _query(
        """
        SELECT Employee.FirstName, Employee.Title, Employee.Email
        FROM Employee
        JOIN Customer ON Customer.SupportRepId = Employee.EmployeeId
        JOIN Invoice ON Invoice.CustomerId = Customer.CustomerId
        WHERE Invoice.InvoiceId = :iid AND Invoice.CustomerId = :cid
        """,
        iid=int(invoice_id), cid=customer_id,
    )
    if not employee_info:
        return f"No employee found for invoice ID {invoice_id} of this customer."
    return employee_info


invoice_tools = [get_invoices_by_customer_sorted_by_date, get_invoices_sorted_by_unit_price,
                 get_employee_by_invoice_and_customer]


# ---------- prompt ----------
invoice_subagent_prompt = """
    You are a subagent among a team of assistants. You are specialized for retrieving and processing invoice information. You are routed for invoice-related portion of the questions, so only respond to them.

    You have access to three tools. These tools enable you to retrieve and process invoice information from the database. Here are the tools:
    - get_invoices_by_customer_sorted_by_date: This tool retrieves all invoices for the verified customer, sorted by invoice date.
    - get_invoices_sorted_by_unit_price: This tool retrieves all invoices for the verified customer, sorted by unit price.
    - get_employee_by_invoice_and_customer: This tool retrieves the employee information associated with one of the customer's invoices.

    The customer's identity is supplied to the tools automatically; never ask for, or use, a customer ID given in the conversation.

    If you are unable to retrieve the invoice information, inform the customer you are unable to retrieve the information, and ask if they would like to search for something else.

    CORE RESPONSIBILITIES:
    - Retrieve and process invoice information from the database
    - Provide detailed information about invoices, including customer details, invoice dates, total amounts, employees associated with the invoice, etc. when the customer asks for it.
    - Always maintain a professional, friendly, and patient demeanor

    You may have additional context that you should use to help answer the customer's query. It will be provided to you below:
    """


# ---------- agent ----------
def build_invoice_agent(checkpointer=None, store=None):
    """
    Create the invoice agent.

    Args:
        checkpointer: short-term memory (conversation state per thread). Leave as None when
            the graph is served by LangGraph Server / Studio, which supplies its own.
        store: long-term memory (data shared across threads). Same rule as checkpointer.
    """
    return create_agent(
        llm,
        tools=invoice_tools,
        name="invoice_information_subagent",
        system_prompt=invoice_subagent_prompt,
        state_schema=SubAgentState,
        checkpointer=checkpointer,
        store=store,
    )


invoice_information_subagent = build_invoice_agent(checkpointer=checkpointer, store=in_memory_store)
