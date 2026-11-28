# 本機編譯：make       清除：make clean
# 需要 TeX Live / MacTeX（含 latexmk）
MAIN = main

all:
	latexmk -pdf $(MAIN).tex

# 送審版：從乾淨狀態重新編譯後複製成 submission.pdf（投稿上傳用）
submission:
	latexmk -C $(MAIN).tex
	latexmk -pdf $(MAIN).tex
	cp $(MAIN).pdf submission.pdf

clean:
	latexmk -C $(MAIN).tex
	rm -f *.bbl *.run.xml

.PHONY: all clean submission
