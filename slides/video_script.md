# Video script: WikiArt to Museum (final presentation)

About 13 to 15 minutes if you read every slide. If D2L sets a shorter limit (for example 10 minutes), use the **short version**: skip slides 3, 4, 9, 14, 16 and 17 and read only the first two sentences on slides 5, 6, 7, 10, 11, 12 and 13.

## How to record (simple steps)

1. **Computer:** open `WikiArt_to_Museum_Final.pptx` in PowerPoint.
2. **PowerPoint:** Slide Show tab → **Record** (or Record Slide Show) → From Beginning. Turn the camera on if your instructor wants your face; the microphone must be on.
3. Read the script below for each slide, then press the right arrow key. The words are also in each slide's speaker notes, which PowerPoint shows while recording.
4. When done, press Esc. Then File → **Export** → Create a Video → Full HD → Create Video. Save it as `WikiArt_to_Museum_video.mp4`.
5. **Check:** play the first and last 30 seconds to make sure the sound works.
6. **D2L:** upload the .mp4. If the file is too big, upload it to Google Drive or YouTube (unlisted), and paste the link in D2L.

Tip: Zoom or the Mac's QuickTime (File → New Screen Recording) also work if PowerPoint recording gives trouble.

## Script, slide by slide

### Slide 1: Title (0:30)

My project asks whether an art-style classifier trained on WikiArt still works on museum digitizations. I tested it on the Metropolitan Museum of Art and the Rijksmuseum. The idea and its two-question framing come from my classmates Mashfika Jahan and Yisihaq Yemiu, used with their agreement. On the right is the same Manet painting in both datasets, which is why I removed every painting that appears in both.

### Slide 2: A small museum gap, and a big artist effect (1:00)

Here is the answer in one slide. I expected a large drop from WikiArt to museum images and found a small one: on painters the model never saw, about 3 points, and every interval includes zero. The bigger effect is artist familiarity: at the Met, paintings by artists that were in training score about 12 points higher, for all three models. One precise point: these are professional museum digitizations, not photos taken in the gallery.

### Slide 3: Two research questions, one pipeline (0:45)

The plan of the talk. I built clean test sets from two museums, labeled them with documented rules and checked a sample by hand, and split WikiArt so no painter appears in more than one split. RQ1 asks how much a WikiArt-only model loses on museum images. RQ2 asks whether a few museum paintings help on the other museum. Then I look at why, and at the errors.

### Slide 4: Labels fixed and checked by hand (1:00)

Neither museum records a style, so labels come from rules: the Wikidata movement of the painting or painter, otherwise a date rule for periods with one dominant style. Labels that clash with the date were dropped and black-and-white photos removed. For the hand check, an AI assistant drafted a verdict for 100 random paintings, and I checked every one myself without seeing that draft. Only my answers count: 92 of 92 decided labels correct, 8 unsure.

### Slide 5: One reconciled RQ1 table (1:15)

This is the table of record. ResNet-50, three seeds, fixed labels. The fair comparison is the unseen-artist rows: 61.1 on WikiArt test, 57.5 at the Met and 58.2 at the Rijksmuseum. As you asked, intervals now resample painters, because paintings by one painter are not independent; with only 81 painters in WikiArt test they are wide. Rijksmuseum macro-F1 is low because 69 percent of that set is Baroque; I come back to that.

### Slide 6: Small, and a large gap is ruled out (1:15)

You pointed out that 'not significant' does not mean 'small'. So each gap now has a painter-level interval and an equivalence test with a 5-point margin fixed in advance. Both gaps are about 3 points and both intervals include zero. The 90 percent intervals go up to about 9 points, so I cannot claim the gap is within 5 points; the test sets are too small for that. What the data do show is that a gap larger than about 10 points is ruled out, for every model. The seen-artist boost at the Met is clearly above zero.

### Slide 7: Every model shows the same small gap (1:15)

The small gap is not specific to ResNet. CLIP and DINOv2 as frozen feature extractors with a linear probe, and CLIP zero-shot, all show the same pattern. On the same paintings CLIP beats ResNet by 8 to 11 points, but CLIP's web data probably contains these famous paintings, so ResNet from ImageNet is the cleanest test. You asked why DINOv2 scores higher on the Met than on WikiArt test: the difference is not significant, and WikiArt test has only 8 Northern Renaissance painters. DINOv2 gets Holbein, half of them, right only 56 percent of the time, so the inversion comes from which painters landed in the test set.

### Slide 8: Known artists add about 12 points at the Met (1:00)

The second half of the story. At the Met, paintings by artists that were in the WikiArt training set score about 12 points higher, and it is the same 12 points for ResNet, CLIP and DINOv2. So it is not a fine-tuning artifact: any model trained on those artists' paintings partly recognizes the painter. That effect is about four times the museum gap, and it is why the split is artist-disjoint and why the headline uses unseen artists only.

### Slide 9: Changing the images does not close the gap (1:00)

Why is there any gap? I changed the museum test images one thing at a time, on all three seeds. Matching colour or JPEG quality changes nothing. Crop helps the Met a little, and it is noisy. Every degradation hurts WikiArt about as much as the museums, so museum scans are not more fragile. Grayscale hurts everywhere, so the model uses colour. One limit: WikiArt comes at 256 pixels, so I can only test lower resolution, not higher.

### Slide 10: Training-time fixes trade styles, not close gaps (1:00)

I also tried fixes at training time. Colour jitter gives a small, borderline gain at the Met, but top-1 accuracy goes down and the seed-level tests are not significant: it moves recall from Baroque to Mannerism rather than improving recognition. Grayscale augmentation, where a fifth of the training images are turned gray, makes the model rely much less on colour, on WikiArt from 8.9 points to 1.2, but museum accuracy only moves by one to two points, and none of it is significant. So colour is not what separates museum scans from WikiArt. CORAL, the domain-adaptation baseline, aligns the WikiArt features to each museum's feature statistics without using any museum labels. It makes every model significantly worse, by 6 to 20 points, because the museums have a different mix of styles and CORAL pulls the classifier toward that mix. There is little image shift to correct.

### Slide 11: Label shift explains the low Rijksmuseum F1 (1:00)

Two label questions from your feedback. First, label shift: if I re-weight each museum so its style mix matches WikiArt's, Rijksmuseum macro-F1 rises by about 10 points for every model, so the low F1 comes from the Baroque-heavy mix, not from how the images look. Second, label source: about half the museum labels come from the date rule. Splitting RQ1 into movement labels and date-rule labels shows no significant difference; all intervals include zero.

### Slide 12: Three strong styles, three weak ones (1:15)

Per style, Realism, Northern Renaissance and Baroque are easy and Romanticism, Mannerism and Rococo are hard, for every model. The striking cell is Rijksmuseum Mannerism, 35 percent against 78 at the Met. I checked all 72 of those paintings. 63 are northern works, mostly Dutch Mannerists like Heemskerck, Wtewael and Goltzius, plus many portraits, while WikiArt's Mannerism is Italian. The model recognizes the few Italian-looking ones but not the Dutch history paintings or the grisailles. The labels follow their rules, but 'Mannerism' at the Rijksmuseum looks different from what WikiArt teaches. That is a construct-validity issue, not a digitization effect.

### Slide 13: Errors sit at style borders, not in the scans (1:15)

The confusion matrices show the same historical neighbours everywhere: Romanticism with Realism, Mannerism and Rococo with Baroque. I took the 30 most confident wrong predictions per museum and tagged the cause. More than half sit at a style boundary, like portraits from 1700 to 1745 that are Baroque by label and Rococo by look. Fifteen percent are label problems, mostly later copies dated into the wrong style. A digitization factor like a frame or an oval format is the main cause in only 7 of 60, and I found no glare, crop or resolution problems.

### Slide 14: RQ2 design, fixed before the run (0:45)

RQ2 asks whether a few labeled paintings from one museum help on the other museum. I fine-tune on 5, 10, 25 or 50 paintings per style from one museum and test on painters that are in neither WikiArt training nor the source museum, in both directions. A control does the same training steps with WikiArt only, to separate the effect of museum images from extra training. Everything was fixed before the run.

### Slide 15: A few museum paintings barely help (1:30)

The answer to RQ2: a few labeled paintings from one museum barely help on the other. Each line starts at zero-shot and adds 5 to 50 paintings per style. All lines are almost flat. The largest gain is ResNet-50 from Met to Rijksmuseum with 50 paintings per style, plus 2.5 points, and its interval just touches zero, p = 0.06. CLIP gains about 2.4 at 25 shots, also not significant. From Rijksmuseum to Met nothing moves, and none of the 24 gains is significant. The control, the same extra training with WikiArt only, gives no gain, and WikiArt accuracy stays at 59 to 61, so nothing is forgotten. What the shots do change is the mix of errors: with 50 Met paintings, Romanticism recall at the Rijksmuseum rises from 39 to 59 but Baroque falls from 59 to 52, plain accuracy drops, and calibration gets worse. This fits RQ1: when the museum gap is only about 3 points, there is little for museum data to fix. Caveat: the Met test set has only 424 paintings, with 17 Realism, so those intervals are wide.

### Slide 16: Stronger models: 70–71; three eras: 87–91 (1:00)

You asked for higher accuracy. A SigLIP probe and a feature ensemble, all chosen on WikiArt validation only, reach about 70 to 71 on six styles for unseen painters at both museums. Most of that gain is on WikiArt itself, so the museum gap grows a little. If styles are merged into three eras, the best model reaches 87 to 91. That changes the research question, so I show it next to the six-style result, not instead of it. Upper-90s on six styles for painters the model never saw is not supported by the data, and I did not get there by dropping the artist-disjoint split.

### Slide 17: The repository is complete (0:45)

Everything is in the GitHub repository: all code and notebooks, the labeling rules and the label for every museum painting, the object IDs with export dates, the overlap and near-duplicate lists, the split, seeds and settings, and the result file behind every table. The README links the three datasets. I release IDs and label maps, not images. And the in-gallery decision: no gallery photo set, stated as a threat and as future work.

### Slide 18: What could make these results wrong (0:45)

Threats. Internal: the derived labels, the overlap removal, and possible contamination of the foundation models; ResNet-50 from ImageNet does not have that problem. External: two Western museums, both professionally digitized, and no gallery photos. Construct: style means a community tag on WikiArt and a rule for the museums, and the Mannerism result shows they can disagree. My numbers are not directly comparable with published 27-style results, because that release has no artist names and so no artist-disjoint split.

### Slide 19: What we learned (0:45)

To conclude. A WikiArt-trained style classifier loses only a few points on professional museum scans, and a gap over 10 points is ruled out. Knowing the artist matters more. A few paintings from one museum do not help on the other. Most errors come from neighbouring styles and from how labels are defined, so better labels are the most promising next step, together with an in-gallery photo test set and more museums.

### Slide 20: Thank you (0:30)

Summary, then questions. Likely questions: why is the gap small (professional scans, same size and JPEG as WikiArt, colour matching changes nothing); is 'not significant' the same as small (no, hence the equivalence test); is CLIP cheating (possibly, which is why ResNet-50 is the clean test); why no gallery photos (not feasible in time, stated as future work); why does few-shot not help (little gap to close; the shots mostly move errors between styles); why so few shots (the design matches a museum labeling a handful of paintings, and 50 is close to all the Met has for Romanticism and Mannerism).
