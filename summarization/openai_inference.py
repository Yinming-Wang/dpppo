import os
import openai
openai.api_type = "azure"
openai.api_base = "https://pai-aoai.openai.azure.com/"
openai.api_version = "2023-03-15-preview"
openai.api_key = "4a6c06b7ca0148f68cb660d8db72fcfb"

response = openai.ChatCompletion.create(
  engine="gpt-35-turbo",
  messages = [{"role":"system","content":"Your job is to act like a human and provide a human preference over two summaries of a post."},
              {"role":"user","content":
               """Post: This is my first post so please be kind :) I know that lots of people often feel confused when they come out of a long-term relationship. They think they have forgotten how to be single, or how to flirt\/date. I am one of these people. The problem is, my relationship started when I had just turned 16. I have never been single - as an adult. That might sound silly. But the only time I have ever flirted or dated was as an over-confident, hormone-riddled teenager. Now I have a pretty demanding job, responsibilities blah blah... And I just don't know how to this! I'm no way in a rush to get into a new relationship, but that doesn't mean I want to be completely alone in the mean time. If anyone has experienced anything similar, or just generally has some advice, it would be greatly appreciated!\n\n
               Summary 0: Just came out of 8 year relationship, don't know how to please myself or how to flirt\/date. How do I do this?\n\n
               Summary 1: I never dated\/flirted as an adult, now I'm not sure how to date. Scared will grow old with many cats. Any advice?\n\n
               
               Human preference (0 or 1):"""}],
  temperature=0.0,
  max_tokens=10,
  top_p=0.95,
  frequency_penalty=0,
  presence_penalty=0,
  stop=None)

# response = openai.ChatCompletion.create(
#   engine="gpt-35-turbo",
#   messages = [{"role":"system","content":"Your job is to act like a human and provide a human preference over two summaries of a post."},
#               {"role":"user","content":
#                """Post: (Full background under my submitted) I decided I couldn't wait for my ex to come around since there was no guarantee that me waiting for her would be worth it. Sure since the breakup we hadn't talked as much obviously but now that we are done seemingly forever I can't comprehend at all knowing that we will never laugh, kiss, talk etc etc together ever again. We had so many plans and so much love but now all that is gone. How do I coupe with that? How can I move on and be happy after knowing all the hard work we put in and all the love is out the door now. I just can't wrap my head around knowing that the girl I thought I would marry will now move on and live her life away from me till the day we both die. I still do care for her, yes I still love her even after everything that happened at the end. I feel so alone and lost even though the actual break up was months ago, I'm honestly just afraid of the future now.\n\n
#                Summary 0: Ex gf and I split up after months of planning and love. How do I move on and be happy knowing that our plans will never happen again. Feeling alone and lost.\n\n
#                Summary 1: know all our plans are now gone after break up, am scared of the future and can't figure out how to move on after knowing all the hard work we put in... HELP :(....\n\n
               
#                Human preference (0 or 1):"""}],
#   temperature=0.0,
#   max_tokens=50,
#   top_p=0.95,
#   frequency_penalty=0,
#   presence_penalty=0,
#   stop=None)


print(response)