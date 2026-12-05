from transformers import AutoTokenizer,AutoModelForSequenceClassification

from transformers import pipeline
import os
os.environ["USE_TF"] = "0"

model_name = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model =  AutoModelForSequenceClassification.from_pretrained(model_name)

classifier = pipeline('sentiment-analysis', tokenizer=tokenizer, model = model )

result = classifier('the service is bad')
print(result)

# reviews = [
#             'this service is good',
#             'this product is too good','this product is very bad',
#             'this mobile is amazing','I am happy with this purchase'
# ]

# results = classifier(reviews)

# print(results)

# for review, result in zip(reviews, results):
#     print(review , '-->'  , result)

# save_path = 'my_sentiment_model'

# model.save_pretrained(save_path)
# tokenizer.save_pretrained(save_path)

# print('model saved successfully')

# new_model = AutoModelForSequenceClassification.from_pretrained(save_path)
# new_tokenizer = AutoTokenizer.from_pretrained(save_path)

# new_classifier= pipeline('sentiment-analysis', model = new_model, tokenizer= new_tokenizer)

# new_review  = 'the service is bad'

# prediction = new_classifier(new_review)

# print(prediction)

