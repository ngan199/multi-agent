"""
Invoice agent: answers billing questions (invoices, prices, support employee) using SQL tools,
built on LangChain's create_agent.

Run (from the project root):  python -m agents.invoice_agent
"""
from langchain.agents import create_agent
from langchain_core.tools import tool

from agents.state import SubAgentState
from common.db import db
from common.llm import llm
from common.memory import checkpointer, in_memory_store


# ---------- tools ----------
@tool
def get_invoices_by_customer_sorted_by_date(customer_id: str) -> list[dict]:
    """
    Look up all invoices for a customer using their ID.
    The invoices are sorted in descending order by invoice date, which helps when the customer wants to view their most recent/oldest invoice, or if
    they want to view invoices within a specific date range.

    Args:
        customer_id (str): customer_id, which serves as the identifier.

    Returns:
        list[dict]: A list of invoices for the customer.
    """
    return db.run(f"SELECT * FROM Invoice WHERE CustomerId = {customer_id} ORDER BY InvoiceDate DESC;")


@tool
def get_invoices_sorted_by_unit_price(customer_id: str) -> list[dict]:
    """
    Use this tool when the customer wants to know the details of one of their invoices based on the unit price/cost of the invoice.
    This tool looks up all invoices for a customer, and sorts the unit price from highest to lowest. In order to find the invoice associated with the customer,
    we need to know the customer ID.

    Args:
        customer_id (str): customer_id, which serves as the identifier.

    Returns:
        list[dict]: A list of invoices sorted by unit price.
    """
    return db.run(
        f"""
        SELECT Invoice.*, InvoiceLine.UnitPrice
        FROM Invoice
        JOIN InvoiceLine ON Invoice.InvoiceId = InvoiceLine.InvoiceId
        WHERE Invoice.CustomerId = {customer_id}
        ORDER BY InvoiceLine.UnitPrice DESC;
        """
    )


@tool
def get_employee_by_invoice_and_customer(invoice_id: str, customer_id: str) -> dict:
    """
    This tool will take in an invoice ID and a customer ID and return the employee information associated with the invoice.

    Args:
        invoice_id (int): The ID of the specific invoice.
        customer_id (str): customer_id, which serves as the identifier.

    Returns:
        dict: Information about the employee associated with the invoice.
    """
    employee_info = db.run(
        f"""
        SELECT Employee.FirstName, Employee.Title, Employee.Email
        FROM Employee
        JOIN Customer ON Customer.SupportRepId = Employee.EmployeeId
        JOIN Invoice ON Invoice.CustomerId = Customer.CustomerId
        WHERE Invoice.InvoiceId = ({invoice_id}) AND Invoice.CustomerId = ({customer_id});
        """,
        include_columns=True,
    )
    if not employee_info:
        return f"No employee found for invoice ID {invoice_id} and customer identifier {customer_id}."
    return employee_info


invoice_tools = [get_invoices_by_customer_sorted_by_date, get_invoices_sorted_by_unit_price,
                 get_employee_by_invoice_and_customer]


# ---------- prompt ----------
invoice_subagent_prompt = """
    You are a subagent among a team of assistants. You are specialized for retrieving and processing invoice information. You are routed for invoice-related portion of the questions, so only respond to them.

    You have access to three tools. These tools enable you to retrieve and process invoice information from the database. Here are the tools:
    - get_invoices_by_customer_sorted_by_date: This tool retrieves all invoices for a customer, sorted by invoice date.
    - get_invoices_sorted_by_unit_price: This tool retrieves all invoices for a customer, sorted by unit price.
    - get_employee_by_invoice_and_customer: This tool retrieves the employee information associated with an invoice and a customer.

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


if __name__ == "__main__":
    import time
    import uuid

    from langchain_core.messages import HumanMessage

    question = ("My customer id is 1. What was my most recent invoice, "
                "and who was the employee that helped me with it?")
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}
    t0 = time.time()
    result = invoice_information_subagent.invoke({"messages": [HumanMessage(content=question)]},
                                                 config=config)
    for message in result["messages"]:
        message.pretty_print()
    print(f"\n[invoice-agent] {len(result['messages'])} messages in {time.time() - t0:.1f}s")
