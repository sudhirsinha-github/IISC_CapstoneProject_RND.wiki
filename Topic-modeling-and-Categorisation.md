<h2>🧠 1. Topic Modeling (Unsupervised)</h2>
Definition: Automatically groups similar text data into topics without using labeled data.


Use Case: Use when you have large volumes of unstructured text (e.g. customer chat logs) and want to discover hidden themes or emerging issues.

<p><strong>✅ Best for:</strong></p>
<ul>
<li>
<p>Discovering <em>unknown</em> or <em>latent</em> themes in text data</p>
</li>
<li>
<p>Grouping chat conversations or queries without predefined labels</p>
</li>
<li>
<p>Use cases like summarizing customer issues or FAQ generation</p>
</li>
</ul>
<p><strong>📌 Common Tool:</strong> <a href="https://maartengr.github.io/BERTopic/"><strong>BERTopic</strong></a></p>
<p><strong>🔧 How It Works:</strong></p>
<ol>
<li>
<p>Text is converted to embeddings using models like Sentence-BERT or DistilBERT.</p>
</li>
<li>
<p>Clustering (e.g., HDBSCAN) groups similar embeddings.</p>
</li>
<li>
<p>Topics are extracted by identifying frequent and important words within each cluster.</p>
</li>
</ol>
<p><strong>✅ Advantages:</strong></p>
<ul>
<li>
<p>No manual labels required</p>
</li>
<li>
<p>Reveals hidden patterns and emerging themes</p>
</li>
<li>
<p>Great for <em>exploratory analysis</em></p>
</li>
</ul>
<p><strong>⚠️ Limitations:</strong></p>
<ul>
<li>
<p>Topics may be abstract or overlapping</p>
</li>
<li>
<p>Cluster labeling is automatic (may need manual inspection)</p>
</li>
<li>
<p>Results can vary depending on embedding and clustering setup</p>
</li>
</ul>
<p><strong>🧪 Sample Use Case:</strong></p>
<pre><code class="language-python">from bertopic import BERTopic

texts = [
    "I need to reset my password",
    "How do I request a refund?",
    "The payment failed on your website",
    ...
]

topic_model = BERTopic()
topics, _ = topic_model.fit_transform(texts)
topic_model.get_topic_info()
</code></pre>
<hr>


```js
#1. Topic Modeling (Unsupervised)

from bertopic import BERTopic
import umap
from sklearn.cluster import KMeans
import pandas as pd

# Example: small set of airline chat snippets
conversations = [
    "I need to reset my account password",
    "I was charged twice for my ticket",
    "Please call me back about my delayed flight",
    "How do I apply for a refund?",
    "Can I change my payment method?",
    "I want to update my contact number",
    "When will my refund be processed?",
    "Schedule a callback for tomorrow",
]

# Custom UMAP and KMeans for small dataset
umap_model = umap.UMAP(n_neighbors=3, n_components=2, metric='cosine', random_state=42)
kmeans_model = KMeans(n_clusters=4, random_state=42)

# Fit BERTopic model
topic_model = BERTopic(umap_model=umap_model, hdbscan_model=kmeans_model)
topics, probs = topic_model.fit_transform(conversations)

# Get topic info as a DataFrame
df_topics = topic_model.get_topic_info()

# Generate topic names from top 3 keywords
df_topics["Topic_Name"] = df_topics["Representation"].apply(lambda x: "_".join(x[:3]))

# Display with readable topic names
print(df_topics[["Topic", "Count", "Topic_Name", "Representative_Docs"]])


```


<h2>🏷️ 2. Text Categorization (Supervised)</h2>

Definition: Learns from labeled examples to classify text into predefined categories.

Use Case: Use when you want to build an intent detection system (e.g. classify queries as "refund", "payment", etc.) with known label sets.


<p><strong>✅ Best for:</strong></p>
<ul>
<li>
<p>Classifying text into <em>known categories</em> (e.g., "account", "refund", "payment", "callback")</p>
</li>
<li>
<p>Building robust intent detection models</p>
</li>
<li>
<p>Applications where labeled training data is available</p>
</li>
</ul>
<p><strong>📌 Common Tools:</strong> Hugging Face Transformers, Scikit-learn, spaCy</p>
<p><strong>🛠️ How It Works (as shown in your code):</strong></p>
<ol>
<li>
<p>You manually label a small dataset with known categories.</p>
</li>
<li>
<p>A pretrained transformer (like DistilBERT) is fine-tuned on this dataset.</p>
</li>
<li>
<p>The model learns to predict the correct category for new/unseen text.</p>
</li>
</ol>
<p><strong>📈 Training Example (from your code):</strong></p>
<pre><code class="language-python"># Supervised fine-tuning with Hugging Face Transformers
from transformers import DistilBertForSequenceClassification, Trainer, TrainingArguments

model = DistilBertForSequenceClassification.from_pretrained("distilbert-base-uncased", num_labels=4)
trainer = Trainer(model=model, args=training_args, train_dataset=dataset)
trainer.train()
</code></pre>
<p><strong>✅ Advantages:</strong></p>
<ul>
<li>
<p>High accuracy with labeled data</p>
</li>
<li>
<p>Predictable, controlled outputs</p>
</li>
<li>
<p>Easily deployed in production (via APIs or pipelines)</p>
</li>
</ul>
<p><strong>⚠️ Limitations:</strong></p>
<ul>
<li>
<p>Requires annotated data (manual effort)</p>
</li>
<li>
<p>Fixed label set (not adaptive to new categories without retraining)</p>
</li>
</ul>
<hr>
<h2>✅ Summary Table</h2>

Feature | Topic Modeling (Unsupervised) | Text Categorization (Supervised)
-- | -- | --
Requires Labels | ❌ No | ✅ Yes
Use Case | Discover topics | Predict known categories
Best for | Exploratory grouping | Accurate classification
Adaptable to new topics | ✅ Yes | ❌ Needs retraining
Tools | BERTopic, LDA | Transformers (Hugging Face)
Output | Topic clusters | Specific class label


```js
from transformers import DistilBertTokenizerFast, DistilBertForSequenceClassification, Trainer, TrainingArguments, pipeline
from datasets import Dataset
import torch
import numpy as np # It's good practice to import numpy

# --- 1. Data Preparation ---
data = [
    ("I need to reset my account password", "account"),
    ("I forgot my login credentials", "account"),
    ("Can you help me update my email address?", "account"),
    ("I want to change my account phone number", "account"),
    ("Unable to access my profile", "account"),
    ("My account is locked after multiple attempts", "account"),
    ("Can I delete my account permanently?", "account"),
    ("How do I link my frequent flyer number?", "account"),
    ("How do I apply for a refund?", "refund"),
    ("When will I get my money back?", "refund"),
    ("The flight was cancelled, I need a refund", "refund"),
    ("I haven’t received the refund yet", "refund"),
    ("Can I get a refund for my missed flight?", "refund"),
    ("What is the refund policy for international tickets?", "refund"),
    ("I was promised a refund but it hasn’t arrived", "refund"),
    ("Is there a cancellation fee if I want a refund?", "refund"),
    ("Can I change my payment method?", "payment"),
    ("The transaction failed but money was deducted", "payment"),
    ("How do I add a new credit card?", "payment"),
    ("Is EMI available for ticket bookings?", "payment"),
    ("I was charged twice for one booking", "payment"),
    ("Do you support PayPal payments?", "payment"),
    ("Can I pay later for my ticket?", "payment"),
    ("I need a payment receipt for reimbursement", "payment"),
    ("Please call me back later", "callback"),
    ("I missed your call, please try again", "callback"),
    ("Can you schedule a callback at 5 PM?", "callback"),
    ("I need a call from a supervisor", "callback"),
    ("Is it possible to get a callback for support?", "callback"),
    ("Call me after 2 hours", "callback"),
    ("I requested a callback but no one called", "callback"),
    ("How do I request a callback online?", "callback")
]

texts, labels = zip(*data)
unique_labels = sorted(list(set(labels)))
label2id = {label: i for i, label in enumerate(unique_labels)}
id2label = {i: label for label, i in label2id.items()}
encoded_labels = [label2id[label] for label in labels]

# --- 2. Tokenizer ---
tokenizer = DistilBertTokenizerFast.from_pretrained("distilbert-base-uncased")

# --- 3. Dataset ---
dataset_dict = {
    "text": list(texts),
    "label": encoded_labels
}
dataset = Dataset.from_dict(dataset_dict)

def tokenize_function(examples):
    return tokenizer(examples["text"], padding="max_length", truncation=True)

print("Tokenizing dataset...")
dataset = dataset.map(tokenize_function, batched=True)
dataset = dataset.remove_columns(["text"])
dataset.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# --- 4. Model ---
model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased",
    num_labels=len(label2id),
    id2label=id2label,
    label2id=label2id
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")
model.to(device)

# --- 5. Training ---
training_args = TrainingArguments(
    output_dir="./flight_chat_classifier",
    num_train_epochs=4,
    per_device_train_batch_size=4,
    logging_dir="./logs",
    logging_steps=10,
    report_to=[]  # disables W&B integration
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

print("\n--- Starting Model Training ---")
trainer.train()
print("--- Training Complete ---")

# --- 6. Inference ---
print("\n--- Performing Inference ---")
# Use the trained model directly from the Trainer object or load from the output directory
classifier = pipeline(
    "text-classification",
    model=model,
    tokenizer=tokenizer,
    device=0 if torch.cuda.is_available() else -1
)

# --- 7. Test Predictions ---
test_inputs = [
    "I need a refund for my flight",
    "I missed my password",
    "I have not got reverse payment for my cancell",
    "Can you call me back tomorrow morning?",
    "I want to know my account balance"
]

for text in test_inputs:
    print(f"\nInput: {text}")
    prediction = classifier(text)
    print("Prediction:", prediction)
```

```js
output

Step | Training Loss
-- | --
10 | 1.359400
20 | 1.159900
30 | 0.885600

--- Training Complete ---

--- Performing Inference ---

Input: I need a refund for my flight
Prediction: [{'label': 'refund', 'score': 0.4685707092285156}]

Input: I missed my password
Prediction: [{'label': 'account', 'score': 0.5573247671127319}]

Input: I have not got reverse payment for my cancell
Prediction: [{'label': 'payment', 'score': 0.36302199959754944}]

Input: Can you call me back tomorrow morning?
Prediction: [{'label': 'callback', 'score': 0.32531049847602844}]

Input: I want to know my account balance
Prediction: [{'label': 'account', 'score': 0.5365785360336304}]</pre></div></div>


```


