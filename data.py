"""Knowledge base and labelled eval set for the HR/IT assistant.

DOCUMENTS
    The pages the assistant can retrieve. Each document has:
      id        unique document id
      title     page title
      text      page body (each page is indexed as one unit)
      metadata  {"department": ..., "version": ...,
                 "status": "current" or "superseded",
                 "superseded_by": id of the NEXT version, or None}
    Old versions are still in the index: nobody removed them when a policy
    was updated. "superseded_by" points to the next version, which may itself
    have been superseded since.

EVAL_QUERIES
    Real questions taken from the assistant's logs, labelled by the HR and IT
    teams. "gold" lists the documents a correct answer must be grounded in.
    Gold labels always point to the CURRENT version of a policy.
"""

DOCUMENTS = [
    # ---------------------------------------------------------------- IT
    {
        "id": "it-vpn-setup",
        "title": "VPN Setup Guide",
        "text": (
            "Install the GlobalConnect VPN client from the Software Center and sign in with "
            "your company account. The VPN is required to reach internal systems such as "
            "the intranet, the HR portal and shared drives from outside the office. "
            "Multi-factor authentication must be set up before the first connection."
        ),
        "metadata": {"department": "IT", "version": 3, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-vpn-troubleshooting",
        "title": "VPN Will Not Connect: First Steps",
        "text": (
            "If the VPN client shows an error or cannot connect, first check that your "
            "internet connection works, then restart the GlobalConnect client. If the "
            "connection still fails, sign out, sign back in and approve the MFA prompt. "
            "Still stuck? Raise a ticket and include the exact error code shown by the "
            "client."
        ),
        "metadata": {"department": "IT", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-remote-access",
        "title": "Remote Access Standard (IT-NET-02)",
        "text": (
            "Connect through the company VPN whenever you use internal systems from outside "
            "the office. Split tunnelling is disabled, so all traffic goes through the VPN "
            "while it is connected. Never use public or shared computers for remote access."
        ),
        "metadata": {"department": "IT", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-error-codes",
        "title": "Error Code Reference",
        "text": (
            "Quick reference for the codes the Service Desk sees most often. Outlook "
            "0x800CCC0E: the mail server cannot be reached; restart Outlook. Teams "
            "caa70004: clear the Teams cache and sign in again. Printer 49.4C02: switch the "
            "printer off and on. SAP 403: your role is missing; ask your manager to request "
            "access. VPN 809: the hotel or public network is blocking the connection; "
            "switch to SSTP mode in the client settings. OneDrive 0x8004de40: check that "
            "you are online, then restart OneDrive. Windows 0xc0000234: account locked "
            "after too many failed sign-ins; wait 30 minutes. BitLocker recovery screen: "
            "call the Service Desk with the key ID shown on screen."
        ),
        "metadata": {"department": "IT", "version": 7, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-sec-04-v1",
        "title": "IT-SEC-04 Password Policy (v1, 2018)",
        "text": (
            "Passwords must be at least 8 characters long and contain a number. Change your "
            "password every 60 days. Never write passwords down or share them."
        ),
        "metadata": {"department": "IT", "version": 1, "status": "superseded", "superseded_by": "it-sec-04-v2"},
    },
    {
        "id": "it-sec-04-v2",
        "title": "IT-SEC-04 Password Policy (v2, 2021)",
        "text": (
            "Passwords must be at least 10 characters long and must be changed every 90 "
            "days. Your last 5 passwords cannot be reused. Accounts lock after 5 failed "
            "sign-in attempts."
        ),
        "metadata": {"department": "IT", "version": 2, "status": "superseded", "superseded_by": "it-sec-04-v3"},
    },
    {
        "id": "it-sec-04-v3",
        "title": "IT-SEC-04 Password and Passphrase Policy (v3, 2024)",
        "text": (
            "Use a passphrase of at least 14 characters, for example four random words. "
            "Passwords no longer expire on a fixed schedule: change yours only if you think "
            "it has been exposed. Multi-factor authentication is mandatory on every "
            "account. Accounts lock after 10 failed sign-in attempts."
        ),
        "metadata": {"department": "IT", "version": 3, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-mfa",
        "title": "Setting Up Multi-Factor Authentication",
        "text": (
            "Install the Authenticator app on your phone and scan the QR code shown on the "
            "sign-in portal. If you get a new phone, move your MFA registration before you "
            "wipe the old one, or ask the Service Desk to reset it."
        ),
        "metadata": {"department": "IT", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-lost-device",
        "title": "Lost or Stolen Equipment",
        "text": (
            "If a company laptop, phone or tablet is lost or stolen, report it to the "
            "Service Desk within 24 hours so the device can be locked and wiped. For "
            "thefts, also file a police report and add the reference number to your ticket."
        ),
        "metadata": {"department": "IT", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-hardware-request",
        "title": "Replacement Laptop or Accessories",
        "text": (
            "Laptops are replaced every four years. To order a replacement laptop, monitor, "
            "headset or docking station, submit form IT-03 in the Service Portal. Your "
            "manager approves the request and delivery takes about 5 working days. New "
            "starters get their kit through onboarding instead."
        ),
        "metadata": {"department": "IT", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-software",
        "title": "Installing Software on Company Computers",
        "text": (
            "Approved applications can be installed from the Software Center without admin "
            "rights. For anything not listed, raise a software request in the Service "
            "Portal; Security reviews new tools within 5 working days."
        ),
        "metadata": {"department": "IT", "version": 4, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-service-portal",
        "title": "Using the Service Portal",
        "text": (
            "Every IT request starts in the Service Portal. Pick the right form, fill it in "
            "and submit it; you get a ticket number by email. Track your open tickets and "
            "requests under My Requests."
        ),
        "metadata": {"department": "IT", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "it-phishing",
        "title": "Reporting Suspicious Emails",
        "text": (
            "If an email looks suspicious, do not click its links or open attachments. Use "
            "the Report Phish button in Outlook. If you already typed your password into a "
            "suspicious page, change it at once and call the Service Desk on 4357."
        ),
        "metadata": {"department": "IT", "version": 2, "status": "current", "superseded_by": None},
    },
    # ---------------------------------------------------------------- HR
    {
        "id": "hr-remote-v1",
        "title": "Remote Work Policy (2022)",
        "text": (
            "Employees may work from home on Fridays, with written approval from their "
            "manager. Working from home on any other day needs a temporary exception "
            "approved by HR."
        ),
        "metadata": {"department": "HR", "version": 1, "status": "superseded", "superseded_by": "hr-remote-v2"},
    },
    {
        "id": "hr-remote-v2",
        "title": "Hybrid Working Policy (2024)",
        "text": (
            "Staff can be remote up to three days a week, on days agreed with their line "
            "manager. Tuesdays and Wednesdays are core office days for every team. A "
            "one-off allowance of 300 EUR for a remote workstation can be claimed through "
            "the expenses process."
        ),
        "metadata": {"department": "HR", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-working-hours",
        "title": "Working Hours and Flexitime",
        "text": (
            "Core hours are 10:00 to 16:00, Monday to Thursday. On Fridays the office "
            "closes at 15:00. Outside core hours you can start and finish when it suits "
            "your work, as long as you record 37.5 hours a week."
        ),
        "metadata": {"department": "HR", "version": 3, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-parental-v1",
        "title": "Parental Leave Policy (2023)",
        "text": (
            "When your baby is born or adopted, the primary caregiver gets 12 weeks of paid "
            "leave and the other parent gets 2 weeks of paternity leave, to be taken in the "
            "first 3 months."
        ),
        "metadata": {"department": "HR", "version": 1, "status": "superseded", "superseded_by": "hr-parental-v2"},
    },
    {
        "id": "hr-parental-v2",
        "title": "Parental Leave Policy (2025)",
        "text": (
            "After the birth or adoption of a child, the primary caregiver receives 16 "
            "weeks of fully paid leave and the secondary caregiver receives 6 weeks. Leave "
            "can be split into blocks during the child's first year. Tell HR at least 8 "
            "weeks before the expected date."
        ),
        "metadata": {"department": "HR", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-dependant-leave",
        "title": "Time Off for Dependants",
        "text": (
            "You can take up to 5 days of paid emergency leave a year when a child, partner "
            "or parent you care for is suddenly ill or their care arrangements break down. "
            "Tell your manager as early as you can on the day."
        ),
        "metadata": {"department": "HR", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-annual-leave",
        "title": "Annual Leave and Public Holidays",
        "text": (
            "Full-time employees get 25 days of paid vacation a year plus public holidays. "
            "Request time off in the HR portal at least two weeks in advance. Up to 5 "
            "unused days can be carried over and must be used by 31 March."
        ),
        "metadata": {"department": "HR", "version": 3, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-sick-leave",
        "title": "Sickness Absence",
        "text": (
            "If you are ill, tell your manager before 10:00 on the first day of absence. A "
            "doctor's note (form HR-09) is required when you are off sick for more than 3 "
            "consecutive days."
        ),
        "metadata": {"department": "HR", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-personal-details",
        "title": "Form HR-12: Change of Personal Details",
        "text": (
            "Use HR-12 to update your home address, the bank account your salary is paid "
            "into, your emergency contact or your legal name. Changes made after the 15th "
            "apply from the next payroll."
        ),
        "metadata": {"department": "HR", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-onboarding",
        "title": "New Starter Onboarding Checklist",
        "text": (
            "Hiring managers must request the new starter's laptop, accounts and building "
            "badge at least 10 working days before the start date. On day one the new "
            "employee completes security training and signs the code of conduct."
        ),
        "metadata": {"department": "HR", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-overtime",
        "title": "Overtime and TOIL",
        "text": (
            "Hourly staff are paid 1.5 times their normal rate for overtime approved in "
            "advance by their manager. Salaried staff take time off in lieu (TOIL) instead, "
            "up to 2 days per month, recorded in the HR portal."
        ),
        "metadata": {"department": "HR", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "hr-grievance",
        "title": "Raising a Concern or Grievance",
        "text": (
            "If you experience harassment, discrimination or bullying, talk to your HR "
            "business partner or use the anonymous Speak Up line. Concerns about your own "
            "manager can go directly to HR. Retaliation against anyone who raises a concern "
            "is a disciplinary offence."
        ),
        "metadata": {"department": "HR", "version": 1, "status": "current", "superseded_by": None},
    },
    # ----------------------------------------------------------- Finance
    {
        "id": "fin-travel-booking",
        "title": "Booking Business Travel",
        "text": (
            "Book flights, trains and hotels through the Egencia travel portal at least 14 "
            "days before the trip. Choose the cheapest flexible fare. Hotels booked outside "
            "the portal are only reimbursed with approval from Finance."
        ),
        "metadata": {"department": "Finance", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "fin-expenses-v1",
        "title": "Travel and Expense Policy (2022)",
        "text": (
            "Submit expense claims with receipts within 60 days of the trip. Hotels are "
            "reimbursed up to 150 EUR per night. Business class is allowed on flights over "
            "4 hours."
        ),
        "metadata": {"department": "Finance", "version": 1, "status": "superseded", "superseded_by": "fin-expenses-v2"},
    },
    {
        "id": "fin-expenses-v2",
        "title": "Travel and Expense Policy (2024)",
        "text": (
            "Submit claims in Concur within 30 days of the trip, with itemised receipts. "
            "Hotel limit: 180 EUR per night in capital cities, 140 EUR elsewhere. Flights "
            "under 6 hours are economy class."
        ),
        "metadata": {"department": "Finance", "version": 2, "status": "current", "superseded_by": None},
    },
    {
        "id": "fin-payroll",
        "title": "Payroll Calendar and Payslips",
        "text": (
            "Salaries are paid on the 25th of each month; when the 25th falls on a weekend, "
            "payment is made on the last working day before it. Payslips appear in the HR "
            "portal two days earlier."
        ),
        "metadata": {"department": "Finance", "version": 1, "status": "current", "superseded_by": None},
    },
    {
        "id": "fin-corporate-card",
        "title": "Corporate Credit Card",
        "text": (
            "Employees who travel more than six times a year can apply for a corporate "
            "card. Use it for flights, hotels and train tickets booked for business trips. "
            "Card spending must be matched with receipts in Concur every month. Personal "
            "use is not allowed."
        ),
        "metadata": {"department": "Finance", "version": 1, "status": "current", "superseded_by": None},
    },
    # -------------------------------------------------------- Facilities
    {
        "id": "fac-badge",
        "title": "Building Access Badges",
        "text": (
            "Your badge opens the doors to your floor and the car park. If it stops "
            "working, visit Security at the main reception. A replacement for a lost badge "
            "costs 15 EUR. Visitors must be signed in and escorted."
        ),
        "metadata": {"department": "Facilities", "version": 1, "status": "current", "superseded_by": None},
    },
]


EVAL_QUERIES = [
    {"id": "q01", "query": "VPN error 809 at the hotel", "gold": ["it-error-codes"]},
    {"id": "q02", "query": "where do I find form HR-12", "gold": ["hr-personal-details"]},
    {"id": "q03", "query": "IT-SEC-04 how often do I need to change my password", "gold": ["it-sec-04-v3"]},
    {"id": "q04", "query": "can I work from home on Fridays?", "gold": ["hr-remote-v2"]},
    {"id": "q05", "query": "how much time off do I get when my baby is born", "gold": ["hr-parental-v2"]},
    {"id": "q06", "query": "I lost my laptop and my badge on the train", "gold": ["it-lost-device", "fac-badge"]},
    {"id": "q07", "query": "deadline for submitting travel expense receipts", "gold": ["fin-expenses-v2"]},
    {"id": "q08", "query": "I clicked a link in a suspicious email", "gold": ["it-phishing"]},
    {"id": "q09", "query": "what date does my salary come in", "gold": ["fin-payroll"]},
    {"id": "q10", "query": "who do I talk to if my manager is bullying me", "gold": ["hr-grievance"]},
    {"id": "q11", "query": "can I take TOIL on a Friday?", "gold": ["hr-overtime"]},
    {"id": "q12", "query": "someone new is joining my team next month, what do I need to order for them", "gold": ["hr-onboarding"]},
    {"id": "q13", "query": "can I install Python on my laptop", "gold": ["it-software"]},
    {"id": "q14", "query": "my kid is sick and I need to stay home tomorrow", "gold": ["hr-dependant-leave"]},
    {"id": "q15", "query": "is it safe to open company files on a hotel PC?", "gold": ["it-remote-access"]},
    {"id": "q16", "query": "GlobalConnect won't start", "gold": ["it-vpn-troubleshooting"]},
    {"id": "q17", "query": "do I have to use Egencia?", "gold": ["fin-travel-booking"]},
    {"id": "q18", "query": "a colleague starts on Monday and has no laptop yet", "gold": ["hr-onboarding"]},
]


DOCS_BY_ID = {}
for _doc in DOCUMENTS:
    DOCS_BY_ID[_doc["id"]] = _doc
