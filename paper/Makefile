export PATH := /Library/TeX/texbin:$(PATH)
# The course style files live in style/. The trailing colon keeps the TeX defaults.
export TEXINPUTS := ./style//:
export BSTINPUTS := ./style//:

MAIN  := main
LATEX := pdflatex -interaction=nonstopmode -halt-on-error
JUNK  := aux bbl blg log out toc fls fdb_latexmk synctex.gz
FAIL  := { grep -A3 '^!' $(MAIN).log; exit 1; }

.PHONY: all clean distclean

# Build the PDF, then remove every intermediate file. A failed build stops
# before the clean, so the log stays for reading.
all: $(MAIN).pdf
	@$(MAKE) --no-print-directory clean

$(MAIN).pdf: $(MAIN).tex results.tex $(wildcard sections/*.tex) refs.bib $(wildcard style/*)
	@$(LATEX) $(MAIN) > /dev/null || $(FAIL)
	@if grep -q '^\\citation' $(MAIN).aux; then bibtex $(MAIN) > /dev/null || { cat $(MAIN).blg; exit 1; }; fi
	@$(LATEX) $(MAIN) > /dev/null || $(FAIL)
	@$(LATEX) $(MAIN) > /dev/null || $(FAIL)
	@command -v pdfinfo >/dev/null 2>&1 && pdfinfo $@ | grep Pages || mdls -name kMDItemNumberOfPages $@

clean:
	@rm -f $(addprefix $(MAIN).,$(JUNK))

distclean: clean
	@rm -f $(MAIN).pdf
