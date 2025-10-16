# Automatic Ticket Classification using Many-to-One RNN + LLM

This project classifies customer support tickets into queues (e.g., Billing, Technical, Delivery)
and prepares the foundation for automatic polite replies using an LLM.

## Steps
1. Run `train_ticket_classifier.py` to train and save the model.
2. Run `test_model.py` to test predictions manually.
3. Later, integrate Gemini API for auto-replies.

Folder Structure:
- artifacts/ : Saved model & tokenizers
- data/ : Optional dataset storage
- scripts/ : Helper scripts

Author: Bebo 💛