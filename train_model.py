# train_model.py

import pandas as pd
import torch
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification, Trainer
from transformers.training_args import TrainingArguments  # ✅ Force correct import

# Debugging: Confirm TrainingArguments source
print("TrainingArguments from:", TrainingArguments.__module__)

# Load and prepare dataset
fake = pd.read_csv('Fake.csv')
real = pd.read_csv('True.csv')
fake['label'] = 0
real['label'] = 1
df = pd.concat([fake[['text', 'label']], real[['text', 'label']]], ignore_index=True)
df = df.sample(frac=1, random_state=42).reset_index(drop=True)
df['label'] = df['label'].astype('int64')

# Split
train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'], random_state=42)
train_ds = Dataset.from_pandas(train_df[['text', 'label']].reset_index(drop=True))
test_ds = Dataset.from_pandas(test_df[['text', 'label']].reset_index(drop=True))

# Tokenization
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

def tokenize(example):
    return tokenizer(example['text'], truncation=True, padding='max_length', max_length=256)

train_ds = train_ds.map(tokenize, batched=True)
test_ds = test_ds.map(tokenize, batched=True)
train_ds.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])
test_ds.set_format('torch', columns=['input_ids', 'attention_mask', 'label'])

# Load model
model = BertForSequenceClassification.from_pretrained('bert-base-uncased', num_labels=2)

# Training args (✅ Compatible with transformers 4.53.2)
training_args = TrainingArguments(
    output_dir="./model",
    eval_strategy="epoch",
    num_train_epochs=2,
    per_device_train_batch_size=8,
    per_device_eval_batch_size=16,
    save_strategy="epoch",
    logging_dir="./logs"
)

# Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=test_ds
)

# Train & Save
trainer.train()
trainer.save_model("./model")
tokenizer.save_pretrained("./model")
print("✅ Training complete. Model saved to ./model")
