"""Run against a fresh, disposable demo database only."""

from playwright.sync_api import expect, sync_playwright

with sync_playwright() as p:
    browser = p.chromium.launch(headless=True)
    page = browser.new_page(viewport={"width": 1440, "height": 1000})
    errors = []
    page.on("pageerror", lambda error: errors.append(str(error)))
    page.goto("http://127.0.0.1:8000", wait_until="networkidle")

    def click(label):
        page.get_by_role("button", name=label, exact=True).first.click()

    expect(page.get_by_text("Supervisor approval required")).to_be_visible()
    page.get_by_label("Demo role").select_option("supervisor")
    for label in ["Approve", "Record feedback", "Save feedback"]:
        click(label)
    expect(page.get_by_text("Update outcome")).to_be_visible()
    click("View trace")
    expect(page.locator("pre")).to_contain_text("trace_id")
    click("Close")
    click("Analytics")
    expect(page.get_by_text("Research models")).to_be_visible()
    click("Customers")
    page.get_by_label("Demo role").select_option("admin")
    click("Import CSV")
    page.locator("input[type=file]").set_input_files("data/import.csv")
    click("Import")
    expect(page.get_by_text("TEL-1301")).to_be_visible()
    click("New case")
    page.locator("select[name=customer_id]").select_option("TEL-1301")
    page.locator("textarea").fill("I am frustrated and want to cancel")
    page.get_by_role("checkbox").check()
    click("Create case")
    click("Analyze case")
    expect(page.get_by_text("Supervisor approval required")).to_be_visible()
    page.set_viewport_size({"width": 390, "height": 844})
    assert page.evaluate("document.body.scrollWidth") <= 390
    assert not errors, errors
    # Exercise the public landing page against the same disposable backend.
    page.route("**/config", lambda route: route.fulfill(json={"demo": False}))
    page.reload()
    click("Sign in")
    expect(page.get_by_label("Access key")).to_be_visible()
    click("Close")
    click("Explore live demo")
    expect(page.locator(".ticket")).to_have_count(5)
    expect(page.get_by_text("TEL-1301")).to_have_count(0)
    expect(page.get_by_role("button", name="Revise")).to_have_count(0)
    click("Customers")
    expect(page.get_by_role("button", name="Import CSV")).to_have_count(0)
    click("New case")
    page.locator("textarea").fill("I want to cancel my plan")
    page.get_by_role("checkbox").check()
    click("Create case")
    click("Analyze case")
    expect(page.get_by_text("Churn risk", exact=True)).to_be_visible()
    expect(page.get_by_role("button", name="Approve")).to_have_count(0)
    click("View trace")
    expect(page.locator("pre")).to_contain_text("trace_id")
    click("Close")
    click("Analytics")
    expect(page.get_by_text("Research models")).to_be_visible()
    click("Exit demo")
    click("Explore live demo")
    expect(page.locator(".ticket")).to_have_count(5)
    assert not errors, errors
    browser.close()
