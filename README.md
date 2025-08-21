import imaplib
import email
from email.header import decode_header
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB


# Step 1: Gmail Login

def login_to_gmail(email_user, email_pass):
    mail = imaplib.IMAP4_SSL("imap.gmail.com")
    mail.login(email_user, email_pass)
    return mail


# Step 2: Fetch Emails

def fetch_emails(mail, num_emails=10):
    mail.select("inbox")
    status, messages = mail.search(None, "ALL")
    email_ids = messages[0].split()
    fetched_emails = []

    for i in email_ids[-num_emails:]:
        res, msg = mail.fetch(i, "(RFC822)")
        for response in msg:
            if isinstance(response, tuple):
                msg = email.message_from_bytes(response[1])
                subject, encoding = decode_header(msg["Subject"])[0]
                if isinstance(subject, bytes):
                    subject = subject.decode(encoding if encoding else "utf-8")
                # Get email body
                if msg.is_multipart():
                    for part in msg.walk():
                        if part.get_content_type() == "text/plain":
                            body = part.get_payload(decode=True).decode(errors="ignore")
                            break
                else:
                    body = msg.get_payload(decode=True).decode(errors="ignore")
                fetched_emails.append(f"{subject} {body}")
    return fetched_emails


# Step 3: Train Naive Bayes Spam Classifier (Sample Dataset)

def train_naive_bayes():
    data = {
        'text': [
            'Congratulations you have won lottery',
            'Free money offer now',
            'Get cheap loans instantly',
            'Meeting scheduled at office',
            'Project deadline is tomorrow',
            'Let’s have a call regarding project'
        ],
        'label': ['spam', 'spam', 'spam', 'ham', 'ham', 'ham']
    }
    df = pd.DataFrame(data)
    vectorizer = CountVectorizer()
    X = vectorizer.fit_transform(df['text'])
    y = df['label']
    model = MultinomialNB()
    model.fit(X, y)
    return model, vectorizer


# Step 4: Predict Emails as Spam/Ham

def predict_spam_or_ham(emails, model, vectorizer):
    X_test = vectorizer.transform(emails)
    predictions = model.predict(X_test)
    for idx, email_text in enumerate(emails):
        print(f"\nEmail {idx+1}:")
        print(f"Content: {email_text[:100]}...")
        print(f"Prediction: {predictions[idx]}")


# Main Execution

if __name__ == "__main__":
    user_email = input("Enter your Gmail: ")
    user_password = input("Enter your Password or App Password: ")

    print("Logging into Gmail...")
    mail = login_to_gmail(user_email, user_password)

    print("Fetching Emails...")
    emails = fetch_emails(mail, num_emails=10)

    print("Training Naive Bayes Classifier...")
    model, vectorizer = train_naive_bayes()

    print("Classifying Emails as Spam or Ham...")
    predict_spam_or_ham(emails, model, vectorizer)

    mail.logout()
