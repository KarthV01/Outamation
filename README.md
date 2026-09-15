# Mortgage Document Intelligence

Mortgage Document Intelligence is a local document-AI pipeline for turning long, mixed-format mortgage packets into searchable, source-grounded information. It was developed around the core challenges of mortgage automation: extracting reliable text from both digital and scanned pages, finding the small number of relevant clauses inside large files, answering questions with page references, and returning important fields in a structured form.

## The problem

A closing package can contain hundreds of pages assembled from disclosures, term sheets, signed forms, recorded instruments, and image-only scans. Applying OCR to every page is slow and can damage text that was already machine-readable, especially names, rates, and monetary values. Native extraction alone, however, misses scanned pages completely.

This project makes that decision page by page. It first evaluates text extracted with PyMuPDF and pdfplumber, routes unusable pages through OCR, normalizes the combined output, and preserves document and page metadata throughout the rest of the pipeline.

## Pipeline scope

The repository provides an end-to-end research workflow:

- native PDF extraction with usability checks;
- scanned-page rendering, preprocessing, and PaddleOCR/Tesseract support;
- overlapping, page-aware chunking;
- local Hugging Face embeddings through LlamaIndex;
- persistent FAISS indexes for semantic retrieval;
- retrieval-augmented question answering with cited source pages;
- structured extraction for fields such as borrower, property, lender, amount, rate, term, and closing date;
- evaluation of OCR speed and character error rate, retrieval hit rates, and normalized answer matches.

OCR engines are benchmarked independently rather than run redundantly in the normal path. The evaluation fixtures use a synthetic mortgage packet, which keeps real borrower information out of the repository and makes the pipeline reproducible without implying production accuracy.

## Design goals

The system favors traceability over opaque automation. Answers are generated from retrieved context, citations map back to page-bearing chunks, indexes can be inspected and reused, and unsupported fields remain empty rather than being guessed. Each stage is separated into a focused Python module so extraction, OCR, chunking, retrieval, generation, and evaluation can be tested or improved independently.

## Boundaries and future direction

This is a command-line research implementation, not a production loan-processing platform. It does not include workflow orchestration, user access controls, compliance review, or a hosted interface. OCR quality still depends on the source scan, general-purpose embeddings can struggle with repetitive legal language, and generated answers require human verification.

The longer-term opportunity is a review system for multi-document loan files with layout-aware extraction, hybrid search, stronger table reconstruction, confidence scoring, and human exception queues. The current project establishes the measurable document-understanding foundation for that system.
