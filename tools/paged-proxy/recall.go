package main

import (
	"fmt"
	"math"
	"sort"
	"strings"
	"unicode"
)

type RecallMatch struct {
	PageID  string
	Label   string
	Score   float64
	Snippet string
	Tokens  int
}

func tokenizeBM25(text string) []string {
	raw := strings.FieldsFunc(text, func(r rune) bool {
		return !unicode.IsLetter(r) && !unicode.IsDigit(r) && r != '_' && r != '.' && r != '/'
	})
	var out []string
	for _, w := range raw {
		lw := strings.ToLower(strings.Trim(w, "./"))
		if len(lw) >= 3 {
			out = append(out, lw)
		}
	}
	return out
}

// ScoreBM25Recall scores non-pinned pages against the incoming prompt and builds
// a compact <= max_injected_tokens [Recalled Context from Page X] block.
func (pm *PageManager) ScoreBM25Recall(query string, cfg ProxyConfig) (RecallMatch, bool) {
	if !cfg.V3Part2.BM25CrossPageRecall.Enabled || strings.TrimSpace(query) == "" {
		return RecallMatch{}, false
	}
	qTerms := tokenizeBM25(query)
	if len(qTerms) == 0 {
		return RecallMatch{}, false
	}

	pm.mu.RLock()
	type doc struct {
		id     string
		label  string
		terms  map[string]int
		length int
		text   string
	}
	var docs []doc
	activeID := pm.activePageID
	for _, id := range pm.order {
		vp, ok := pm.pages[id]
		if !ok || vp.Pinned || id == activeID {
			continue
		}
		var sb strings.Builder
		sb.WriteString(vp.Label)
		sb.WriteByte(' ')
		sb.WriteString(strings.Join(vp.FilePaths, " "))
		sb.WriteByte(' ')
		sb.WriteString(strings.Join(vp.Identifiers, " "))
		sb.WriteByte(' ')
		if len(vp.rawData) > 0 {
			sb.Write(vp.rawData)
		} else {
			sb.WriteString(vp.RollingSummary)
		}
		txt := sb.String()
		toks := tokenizeBM25(txt)
		if len(toks) == 0 {
			continue
		}
		tf := make(map[string]int, len(toks))
		for _, t := range toks {
			tf[t]++
		}
		docs = append(docs, doc{id: id, label: vp.Label, terms: tf, length: len(toks), text: txt})
	}
	pm.mu.RUnlock()

	if len(docs) == 0 {
		return RecallMatch{}, false
	}

	avgLen := 0.0
	for _, d := range docs {
		avgLen += float64(d.length)
	}
	avgLen /= float64(len(docs))
	if avgLen < 1.0 {
		avgLen = 1.0
	}

	df := make(map[string]int)
	seenQ := make(map[string]bool)
	var uniqueQ []string
	for _, qt := range qTerms {
		if !seenQ[qt] {
			seenQ[qt] = true
			uniqueQ = append(uniqueQ, qt)
			for _, d := range docs {
				if d.terms[qt] > 0 {
					df[qt]++
				}
			}
		}
	}

	const k1 = 1.5
	const b = 0.75
	nDocs := float64(len(docs))

	type candidate struct {
		doc   doc
		score float64
	}
	var cands []candidate
	for _, d := range docs {
		score := 0.0
		for _, qt := range uniqueQ {
			f := float64(d.terms[qt])
			if f == 0 {
				continue
			}
			idf := math.Log(1.0 + (nDocs-float64(df[qt])+0.5)/(float64(df[qt])+0.5))
			denom := f + k1*(1.0-b+b*(float64(d.length)/avgLen))
			score += idf * (f * (k1 + 1.0)) / denom
		}
		if score >= cfg.V3Part2.BM25CrossPageRecall.MinScore {
			cands = append(cands, candidate{doc: d, score: score})
		}
	}
	if len(cands) == 0 {
		return RecallMatch{}, false
	}
	sort.Slice(cands, func(i, j int) bool { return cands[i].score > cands[j].score })

	best := cands[0]
	maxChars := cfg.V3Part2.BM25CrossPageRecall.MaxInjectedTokens * 3
	snippet := strings.TrimSpace(best.doc.text)
	if len(snippet) > maxChars {
		snippet = snippet[:maxChars]
	}
	block := fmt.Sprintf("[Recalled Context from Page %s (%s, bm25=%.2f)]\n%s", best.doc.id, best.doc.label, best.score, snippet)
	return RecallMatch{
		PageID:  best.doc.id,
		Label:   best.doc.label,
		Score:   best.score,
		Snippet: block,
		Tokens:  EstimateTokens(block),
	}, true
}