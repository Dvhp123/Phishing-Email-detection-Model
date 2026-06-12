"""
generate_dataset.py
Generates a synthetic labeled dataset of phishing and legitimate emails.
Saves to data/phishing_emails.csv
"""

import random
import pandas as pd
import os

random.seed(42)

# ─────────────────────────────────────────────
# Phishing email templates
# ─────────────────────────────────────────────
PHISHING_SUBJECTS = [
    "URGENT: Your account has been compromised!",
    "Action Required: Verify your banking credentials",
    "You have won a $1,000,000 prize! Claim now",
    "Your PayPal account is limited – click here",
    "Security Alert: Unusual login detected",
    "FINAL NOTICE: Your account will be suspended",
    "Confirm your identity immediately",
    "FREE Gift Card – limited time offer!",
    "Your password expires in 24 hours",
    "Important: Update your billing information NOW",
    "Congratulations! You've been selected",
    "Verify your email address immediately",
    "Your Netflix subscription has been cancelled",
    "Account suspension notice",
    "ALERT: Suspicious transaction detected",
]

PHISHING_BODIES = [
    """Dear Customer,

We have detected suspicious activity on your account. 
Your account will be SUSPENDED unless you verify your identity within 24 hours.

Click here to verify: http://192.168.1.1/verify-account.php?id=839281
Or visit: http://paypa1-secure-login.xyz/verify

Username: [your email]
Password: [your password]

Failure to comply will result in permanent account closure.

Regards,
Security Team""",

    """CONGRATULATIONS!!!

You have been selected as our lucky winner!
Claim your $5,000 Amazon gift card NOW before it expires!

Click here: http://free-gifts4u.ru/claim?token=abc123&redirect=evil.com

Hurry! This offer expires in 2 hours.
Act NOW!!!""",

    """Dear Valued User,

Your bank account shows unusual activity. To prevent unauthorized access,
please click the link below and re-enter your credentials IMMEDIATELY:

http://www.secure-banklogin.tk/confirm?acct=verify&session=expired

Include: Full name, SSN, Card number, CVV, Expiry date

This is URGENT. Do not ignore this message.

Bank Security Department""",

    """Alert: Your password will expire in 24 hours.

Please update your credentials immediately to avoid losing access.
Click here: http://login-update.phish.net/reset?user=target@email.com

Enter your current password and new password to continue.
URGENT ACTION REQUIRED.""",

    """You have a PENDING DELIVERY. 

Your package #8372819 could not be delivered.
Pay a small customs fee of $1.99 to release it:
http://parcel-fee-payment.xyz/pay?id=8372819&fee=199cents

FAILURE TO PAY WITHIN 48 HOURS WILL RESULT IN PACKAGE RETURN.""",
]

PHISHING_URLS = [
    "http://192.168.1.1/login",
    "http://paypa1-secure.xyz/verify",
    "http://free-amazon-gift.ru/claim",
    "http://bank-secure-alert.tk/confirm",
    "http://login-verify.phish.net/reset",
    "http://account-suspended.xyz/restore",
    "http://win-prizes.ru/collect?id=12345",
    "http://click-here-update.xyz/billing",
    "http://secure-paypal-login.info/verify",
    "http://netflix-cancel.xyz/reactivate",
]

PHISHING_SENDERS = [
    "noreply@paypa1-secure.xyz",
    "security@bank-alert.tk",
    "support@free-gifts4u.ru",
    "alert@account-verify.net",
    "admin@prize-winner.xyz",
    "billing@netflix-cancel.info",
    "team@amazon-reward.ru",
    "help@login-update.phish.net",
    "no-reply@urgent-action.xyz",
    "customer@secure-bank-alert.com",
]

# ─────────────────────────────────────────────
# Legitimate email templates
# ─────────────────────────────────────────────
LEGIT_SUBJECTS = [
    "Your monthly statement is ready",
    "Meeting scheduled for tomorrow at 10 AM",
    "Project update: Q3 deliverables",
    "Welcome to our newsletter",
    "Your order has been shipped",
    "Invitation to connect on LinkedIn",
    "Weekly team standup notes",
    "Invoice #INV-2024-001 attached",
    "Happy Birthday from your friends at TechCorp",
    "Your appointment is confirmed",
    "New comment on your blog post",
    "Reminder: Webinar tomorrow at 2 PM",
    "Your GitHub pull request was merged",
    "AWS billing summary for November",
    "Package delivered successfully",
]

LEGIT_BODIES = [
    """Hi there,

Your monthly bank statement for November 2024 is now available.
You can view it by logging into your account at https://www.mybank.com/statements

Account balance: $2,345.67
Statement period: Nov 1 – Nov 30, 2024

If you have any questions, please contact support@mybank.com.

Best regards,
Customer Service Team
MyBank Inc.""",

    """Hi Team,

Just a reminder that we have our weekly standup tomorrow at 10:00 AM EST.
Meeting link: https://meet.google.com/abc-defg-hij

Agenda:
- Sprint review
- Blockers discussion
- Next steps

See you there!
Sarah""",

    """Dear John,

Thank you for your order! We're happy to let you know that your package has shipped.

Order #: ORD-20241125-8821
Items: 2x Wireless Headphones
Tracking: https://tracking.fedex.com/track?id=788234987234

Expected delivery: Nov 28, 2024

Questions? Reply to this email or visit https://support.shop.com

Thank you for shopping with us!
ShopCo Customer Care""",

    """Hello,

Your GitHub pull request #247 "Fix authentication bug" has been successfully merged into main.

Repository: myorg/myproject
Merged by: jane.doe
View changes: https://github.com/myorg/myproject/pull/247

Thanks for your contribution!
GitHub""",

    """Hi David,

Your AWS bill for November 2024 is ready.

Total amount due: $48.32
Due date: December 15, 2024
View invoice: https://console.aws.amazon.com/billing/home

Services used:
- EC2: $28.10
- S3: $12.50
- CloudFront: $7.72

Best,
AWS Billing Team""",
]

LEGIT_URLS = [
    "https://www.mybank.com/statements",
    "https://meet.google.com/abc-defg-hij",
    "https://tracking.fedex.com/track?id=123",
    "https://github.com/myorg/myproject/pull/247",
    "https://console.aws.amazon.com/billing",
    "https://www.linkedin.com/in/johndoe",
    "https://support.shop.com/orders",
    "https://calendar.google.com/event?id=xyz",
    "https://docs.google.com/document/d/abc",
    "https://www.youtube.com/watch?v=def",
]

LEGIT_SENDERS = [
    "noreply@mybank.com",
    "sarah@company.com",
    "orders@shopco.com",
    "noreply@github.com",
    "billing@amazon.com",
    "invite@linkedin.com",
    "team@newsletter.io",
    "support@fedex.com",
    "alerts@aws.amazon.com",
    "calendar@google.com",
]


def generate_email(label: int) -> dict:
    """Generate a single labeled email sample."""
    if label == 1:  # Phishing
        subject = random.choice(PHISHING_SUBJECTS)
        body = random.choice(PHISHING_BODIES)
        url = random.choice(PHISHING_URLS)
        sender = random.choice(PHISHING_SENDERS)
        # Add some variation
        body = body + f"\n\nLink: {url}"
        exclaim = "!" * random.randint(1, 5)
        subject = subject.replace("!", exclaim)
    else:  # Legitimate
        subject = random.choice(LEGIT_SUBJECTS)
        body = random.choice(LEGIT_BODIES)
        url = random.choice(LEGIT_URLS)
        sender = random.choice(LEGIT_SENDERS)

    return {
        "sender": sender,
        "subject": subject,
        "body": body,
        "url": url if random.random() > 0.1 else "",
        "label": label,
    }


def main():
    print("[*] Generating phishing email dataset...")
    records = []

    # Generate phishing emails
    for _ in range(2000):
        records.append(generate_email(1))

    # Generate legitimate emails
    for _ in range(2000):
        records.append(generate_email(0))

    # Shuffle
    random.shuffle(records)

    df = pd.DataFrame(records)
    df["label_name"] = df["label"].map({1: "Phishing", 0: "Safe"})

    os.makedirs(os.path.dirname(os.path.abspath(__file__)), exist_ok=True)
    out_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phishing_emails.csv")
    df.to_csv(out_path, index=False)
    print(f"[OK] Dataset saved -> {out_path}")
    print(f"    Total samples : {len(df)}")
    print(f"    Phishing      : {df['label'].sum()}")
    print(f"    Safe          : {(df['label'] == 0).sum()}")


if __name__ == "__main__":
    main()
