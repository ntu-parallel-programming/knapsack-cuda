# 本機編譯：make       清除：make clean
# 需要 TeX Live / MacTeX（含 latexmk）
MAIN = main

all:
	latexmk -pdf $(MAIN).tex

# 送審版：main.tex 為 \\submissiontrue 時，從乾淨狀態重新編譯後複製成 submission.pdf（投稿上傳用）
submission:
	@grep -q '^\\submissiontrue' $(MAIN).tex || { echo "main.tex is not in submission mode (\\submissiontrue)"; exit 1; }
	latexmk -C $(MAIN).tex
	latexmk -pdf $(MAIN).tex
	cp $(MAIN).pdf submission.pdf

# 最終版：main.tex 為 \\submissionfalse 時，從乾淨狀態重新編譯後複製成 camera-ready.pdf（camera-ready 上傳用）
camera-ready:
	@grep -q '^\\submissionfalse' $(MAIN).tex || { echo "main.tex is not in camera-ready mode (\\submissionfalse)"; exit 1; }
	latexmk -C $(MAIN).tex
	latexmk -pdf $(MAIN).tex
	cp $(MAIN).pdf camera-ready.pdf

clean:
	latexmk -C $(MAIN).tex
	rm -f *.bbl *.run.xml

.PHONY: all clean submission camera-ready
