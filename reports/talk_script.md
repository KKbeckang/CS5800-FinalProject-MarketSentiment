# Talk script: Be Fearful When Others Are Greedy?

Word for word, for the nine talk slides of `presentation.pptx`. The talk follows the process, not the result: four surprises on the way from posts to a forecast test, and the answer only at the end. 613 words: about 4:30 at 135 words per minute, about 4:55 at a slower 125. The seconds after each slide are the target; together they make 4:30. If you run long, shorten slide 4 to its first two sentences. The references slide (10) is not part of the timed talk: leave it up during questions.

---

## 1 · Cover (20 s)

Hi everyone, I'm Rongda. Warren Buffett said: be fearful when others are greedy. We asked whether the Gain and Loss posts on r/wallstreetbets can predict a 5% fall or rise in SPY within 20 trading days. The answer takes one line, so this talk is about how we got there, and four surprises along the way.

## 2 · Surprise 1: a Gain post is not a greed signal (35 s)

The obvious idea is to count Gain posts: lots of people bragging means greed, so a fall is coming. Surprise one came when we plotted the April 2025 tariff crash. On the two crash days, Gain posts jumped, but 117 of them were bearish bets that paid off, and only 11 were bullish. People were winning on puts, shorts and inverse ETFs. So a Gain label can mean fear. We needed the direction of each bet.

## 3 · Surprise 2: the bet is in the screenshot (40 s)

Surprise two: the direction is in the screenshot, not the title. Titles rarely say call or put; the brokerage screenshot does. So we collected 329,000 posts, aligned each to the next market close, ran OCR on 180,000 posts with images, and labeled direction with keyword rules. In my blind check, screenshot labels were right 29 times out of 31. We also trained a text model on the post text: AUC 0.68. But one rule, "is it an index post?", already gets 0.64. The model learned tickers, not bets.

## 4 · Four classes (20 s)

With direction, we cross Gain or Loss with bullish or bearish. Greed is bullish bets that paid off. Fear is bullish bets that lost, plus bearish bets that paid off. Each is a daily share, as a z-score against the past 60 trading days.

## 5 · Surprise 3: the textbook test finds echoes in noise (45 s)

Next question: does the index lead the market, or echo it? The textbook tool is a Granger test. Surprise three: we ran it on two unrelated, simulated series, and with 189 days and 20 lags it called them an echo every single time. With 1,700 days, still 23%. The index has a long memory, and the formula underestimates the noise. So we used circular shifts: slide the whole index at least 60 trading days, wrapping the end to the front. Its rhythm stays; its timing with prices breaks. We do that 500 times, and the p-value is where the real timing ranks.

## 6 · With a fair test, the echo is real (30 s)

With the fair test, the echo is real. Past returns predict greed and fear better than all 500 shifts: p equals 0.002, the smallest possible, and 0.016 after Holm correction. The other way, the index predicting future returns, p is 0.87 or higher. In the chart, greed and fear react to the day before the posts, then go flat.

## 7 · Surprise 4: a model worse than a coin flip (40 s)

Then the forecasting test. Surprise four: before adding anything from Reddit, our price-only drawdown model scored an AUC of 0.43, worse than a coin flip. I assumed a bug. But volatility alone scores 0.65, so the features do carry information. By year, the model swings from 0.32 in 2024 to 0.79 in the test year: the market drifts. That is why every comparison is walk-forward with a 20-day gap, on the same days, and the test year stayed locked until one final run.

## 8 · Direction adds no forecasting power (15 s)

In that setup, adding direction on top of price, FinBERT and the plain Gain share changes nothing. Fifteen of sixteen intervals include zero, and the exception is negative. Before the test year, the linear models' intervals top out at 0.003.

## 9 · Three lessons from the process (25 s)

Three lessons from the process. Read the bet, not the label. Test against shifted time, because the textbook test finds echoes in noise. Lock the exam, and expect drift. The answer itself: Gain and Loss posts echo the market; they do not lead it. My hand check puts label precision at 90.8%, so this is not just bad labels. Thank you. Happy to take questions.

---

## If asked

**"How do you know the shifted test is not fooled too?"**
The same simulation checks it: on unrelated series, the shifted version keeps false alarms low where the textbook version fails, and a unit test in `tests/test_lead_lag.py` checks both. The forward test also holds past 1, 5, 20 and 60-day returns, volatility and the VIX constant, and Holm corrects across the 8 index columns.

**"Did you try anything else?"**
Yes, all on days before the test year: other horizons, four robustness checks, six models including random forest and gradient boosting, a LASSO path, a hidden Markov model of calm and stressed markets, screenshot age and a feedback loop. None changes the answer. The backup slide "What else we explored" has the list.

**"A bear who wins on puts isn't fearful."**
Agreed, that is an assumption, so I tested both parts of fear separately. Both are echoes: they rise after the market falls. If you count bearish gains as greed instead, greed becomes roughly the share of all gains, which is the direction-blind baseline, and that adds nothing either.

**"Only four or five posts a day have a direction. Isn't that just noise?"**
About half of the day-to-day variance is sampling noise, yes. But the echo shows up very clearly, so the index does carry signal. It's the forward direction that is empty. A small effect could still hide in the noise, and the report says so.

**"Why not a better text model?"**
I tried character n-grams and frozen FinBERT and Qwen embeddings. The best AUC is 0.70, and inside index posts it is only about 0.55. The text mostly tells you the ticker, not the position. I did not fine-tune a transformer; on a CPU that would take hours.

**"Isn't a 0.43 baseline a problem for the comparison?"**
The null also holds where the baseline works: rebounds at about 0.74, the eight-stock panel, and the test year at 0.79. And the lead-lag tests use daily returns, not the 5% event, so they don't depend on that baseline at all.
