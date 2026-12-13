# Error Analysis — `exp14t3_mind_cagate_cognews` (20,000 Dev impressions)

- **Failed impressions (`NDCG@10 = 0`):** 5,073 (25.36%)

| Nguyên nhân (Cause) | Tỷ lệ trên ca lỗi | Tỷ lệ trên ca đúng | Lift (Fail/OK) |
|---|---:|---:|---:|
| `many_candidates` | 50.46% | 16.59% | 3.04× |
| `topic_shift` | 30.77% | 13.57% | 2.27× |
| `empty_history` | 4.08% | 2.28% | 1.79× |
| `no_entity_click` | 21.35% | 16.93% | 1.26× |
| `short_history` | 15.45% | 13.90% | 1.11× |
| `popular_click` | 13.29% | 13.74% | 0.97× |
| `no_abstract_click` | 6.11% | 10.22% | 0.60× |
| `cold_click` | 6.43% | 14.26% | 0.45× |

## Case Studies thực tế từ MIND Dev

### Case 1: Impression `6` (`topic_shift`, 58 ứng viên)
- **Nhãn nguyên nhân:** `short_history`, `topic_shift`, `no_entity_click`, `many_candidates`
- **Trọng số CA-Gate:** `content`=13.1%, `cf`=3.9%, `seq`=24.4%, `cog_news`=34.4%, `popularity`=24.1%
- **Lịch sử đọc gần nhất:** [sports] The Warriors' fall from glory, explained; [lifestyle] 50 secrets it's OK to keep from your partner; [lifestyle] Katie Holmes Talks About That Bra and Cardigan Moment
- **Bài người dùng thực sự click:** [finance] Supporting your adult children can ruin your retirement plans
- **Top-3 mô hình gợi ý:** [sports] This was uglier than a brawl. And Myles Garrett deserves suspension for rest of year after helmet attack.; [lifestyle] Please Don't Yell at Your Dog!; [sports] Maryland men's soccer Big Ten tournament semifinals preview: No. 1 seed Indiana

### Case 2: Impression `10` (`many_candidates`, 110 ứng viên)
- **Nhãn nguyên nhân:** `many_candidates`
- **Trọng số CA-Gate:** `content`=19.3%, `cf`=6.2%, `seq`=15.6%, `cog_news`=41.6%, `popularity`=17.3%
- **Lịch sử đọc gần nhất:** [health] What Are Keto Headaches? We Asked the Experts; [news] Fall colors in Forest Park; [lifestyle] Get a Peek At What Home Trends Are for 2020
- **Bài người dùng thực sự click:** [foodanddrink] The Unlikely Star of My Family's Thanksgiving Table
- **Top-3 mô hình gợi ý:** [health] A sensible, carb-conscious eating plan for type 2 diabetes; [lifestyle] I've been writing about tiny homes for a year and finally spent 2 nights in a 300-foot home to see what it's all about   here's how it went; [health] Experts Explain Why You Might Want to Stop Sleeping on Your Stomach and How to Do It

### Case 3: Impression `17` (`no_entity_click`, 14 ứng viên)
- **Nhãn nguyên nhân:** `short_history`, `topic_shift`, `no_entity_click`
- **Trọng số CA-Gate:** `content`=11.0%, `cf`=2.5%, `seq`=27.6%, `cog_news`=24.4%, `popularity`=34.5%
- **Lịch sử đọc gần nhất:** [news] The Woman Who Flipped Off Trump Has Won an Election in Virginia; [entertainment] A guide to the 2019 People's Choice Awards nominees' significant others; [news] Bannon says Stone was Trump campaign link to WikiLeaks
- **Bài người dùng thực sự click:** [movies] The most talked about movie moments of the 2010s
- **Top-3 mô hình gợi ý:** [entertainment] THEN AND NOW: What all your favorite '90s stars are doing today; [news] Dozens of Colorado sheriffs say they won't enforce red flag gun law; [news] U.S. 'flexible' on military exercises with South Korea as North demands cancellation

### Case 4: Impression `23` (`topic_shift_3`, 133 ứng viên)
- **Nhãn nguyên nhân:** `short_history`, `topic_shift`, `many_candidates`
- **Trọng số CA-Gate:** `content`=14.5%, `cf`=6.4%, `seq`=23.2%, `cog_news`=36.4%, `popularity`=19.4%
- **Lịch sử đọc gần nhất:** [foodanddrink] How To Open a Can Without a Can Opener; [foodanddrink] A Chef Shares the Secret Ingredient Your Mac and Cheese Is Missing; [tv] Teresa Giudice, daughters reunite with Joe in Italy: See the pic!
- **Bài người dùng thực sự click:** [health] 'Velvety' Appearance of Woman's Palms Was a Sign of Lung Cancer; [sports] Opinion: Colin Kaepernick is about to get what he deserves: a chance
- **Top-3 mô hình gợi ý:** [foodanddrink] The Real Reason McDonald's Keeps the Filet-O-Fish on Their Menu; [foodanddrink] The Tastiest Grocery Store Turkeys Ranked!; [foodanddrink] You can start cooking your pasta in cold water   Alton Brown has been doing it for years

### Case 5: Impression `28` (`empty_history`, 121 ứng viên)
- **Nhãn nguyên nhân:** `empty_history`, `many_candidates`
- **Trọng số CA-Gate:** `content`=16.9%, `cf`=11.5%, `seq`=0.0%, `cog_news`=33.4%, `popularity`=38.3%
- **Lịch sử đọc gần nhất:** *(Rỗng)*
- **Bài người dùng thực sự click:** [foodanddrink] Chuck E. Cheese just got major makeover   and axed the animal band
- **Top-3 mô hình gợi ý:** [finance] Aston Martin has a lot riding on its new $189,000 SUV; [news] Wisconsin bus driver saves children wandering in snow, as deadly Arctic air mass grips US; [news] Drug trafficking through Venezuela has skyrocketed, says U.S. military chief

### Case 6: Impression `82` (`topic_shift_5`, 87 ứng viên)
- **Nhãn nguyên nhân:** `topic_shift`, `many_candidates`
- **Trọng số CA-Gate:** `content`=14.4%, `cf`=4.5%, `seq`=21.0%, `cog_news`=41.0%, `popularity`=19.2%
- **Lịch sử đọc gần nhất:** [health] Expectant Mom Recalls Having Heartbreaking Embryo Reduction After Getting Pregnant with Triplets; [health] How To Help Boys Deal With Anger; [lifestyle] Hidden Camera Captures Cat And Baby Having The Cutest Conversation
- **Bài người dùng thực sự click:** [movies] Pregnant Eva Amurri Martino Reveals Split From Husband Kyle Martino
- **Top-3 mô hình gợi ý:** [health] Here's What It Means If You Have Ridges on Your Nails; [health] How to Get Rid of Skin Tags, According to a Dermatologist; [health] Halle Berry Shares Photo of 6-Pack Abs on Instagram and Her Fans are Freaking Out
