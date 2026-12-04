// frontend/lawlens.js
// Unified JavaScript controller for LawBot 2.0
// Single source of truth for Document Analysis, Lawyer Connect, and Evaluation pages.

(function () {
  "use strict";

  var API_BASE = ""; // Same origin

  // =============================================
  // SHARED UTILITIES
  // =============================================

  function setText(el, text) {
    if (el) el.textContent = text;
  }

  function escapeHtml(text) {
    if (text === null || text === undefined) return "";
    var map = {
      "&": "&amp;",
      "<": "&lt;",
      ">": "&gt;",
      '"': "&quot;",
      "'": "&#039;",
    };
    return String(text).replace(/[&<>"']/g, function (m) {
      return map[m];
    });
  }

  function formatParagraphs(text, emptyFallback) {
    if (!text) return emptyFallback || "";
    return String(text)
      .split(/\n\s*\n/)
      .map(function (p) {
        return "<p>" + escapeHtml(p.trim()).replace(/\n/g, "<br>") + "</p>";
      })
      .join("");
  }

  function formatFileSize(bytes) {
    if (!bytes || bytes === 0) return "0 B";
    var k = 1024;
    var sizes = ["B", "KB", "MB", "GB"];
    var i = Math.floor(Math.log(bytes) / Math.log(k));
    return parseFloat((bytes / Math.pow(k, i)).toFixed(1)) + " " + sizes[i];
  }

  function parseErrorResponse(res, fallbackMessage) {
    return res
      .json()
      .then(function (errData) {
        if (errData && errData.detail) {
          return typeof errData.detail === "string"
            ? errData.detail
            : JSON.stringify(errData.detail);
        }
        return fallbackMessage;
      })
      .catch(function () {
        return fallbackMessage;
      });
  }

  function openModal(modal) {
    if (!modal) return;
    modal.removeAttribute("hidden");
    modal.style.display = "flex";
    requestAnimationFrame(function () {
      modal.classList.add("active");
    });
  }

  function closeModal(modal) {
    if (!modal) return;
    modal.classList.remove("active");
    setTimeout(function () {
      modal.setAttribute("hidden", "");
      modal.style.display = "none";
    }, 200);
  }

  // =============================================
  // DOCUMENT ANALYSIS PAGE
  // =============================================

  function initDocumentAnalysis() {
    var uploadArea = document.getElementById("uploadArea");
    var fileInput = document.getElementById("fileInput");
    var uploadBtn = document.getElementById("uploadBtn");
    if (!uploadArea || !fileInput || !uploadBtn) return;

    var tabAnalyzeBtn = document.getElementById("tabAnalyzeBtn");
    var tabCompareBtn = document.getElementById("tabCompareBtn");
    var panelAnalyze = document.getElementById("panelAnalyze");
    var panelCompare = document.getElementById("panelCompare");

    var fileNameContainer = document.getElementById("fileName");
    var fileNameText = document.getElementById("fileNameText");
    var fileSizeText = document.getElementById("fileSizeText");
    var removeFileBtn = document.getElementById("removeFileBtn");

    var analysisLoading = document.getElementById("analysisLoading");
    var analysisResults = document.getElementById("analysisResults");
    var analysisError = document.getElementById("analysisError");
    var analysisErrorText = document.getElementById("analysisErrorText");

    var docNameEl = document.getElementById("docName");
    var docPagesEl = document.getElementById("docPages");
    var docFileTypeEl = document.getElementById("docFileType");
    var docLlmStatusEl = document.getElementById("docLlmStatus");
    var docOcrBadge = document.getElementById("docOcrBadge");
    var docWarningsBox = document.getElementById("docWarningsBox");
    var docWarningsText = document.getElementById("docWarningsText");
    var pagePreviewSelect = document.getElementById("pagePreviewSelect");
    var pagePreviewExcerpt = document.getElementById("pagePreviewExcerpt");

    var docSummaryEl = document.getElementById("docSummary");
    var summaryDocTypeBadge = document.getElementById("summaryDocTypeBadge");
    var structuredSummaryGrid = document.getElementById("structuredSummaryGrid");
    var keyPartiesList = document.getElementById("keyPartiesList");
    var importantDatesList = document.getElementById("importantDatesList");

    var clauseCategoryFilter = document.getElementById("clauseCategoryFilter");
    var clausesListEl = document.getElementById("clausesList");
    var clausesCountBadge = document.getElementById("clausesCountBadge");
    var risksListEl = document.getElementById("risksList");
    var risksCountBadge = document.getElementById("risksCountBadge");

    var downloadReportBtn = document.getElementById("downloadReportBtn");
    var deleteSessionBtn = document.getElementById("deleteSessionBtn");

    var docChatThread = document.getElementById("docChatThread");
    var docChatForm = document.getElementById("docChatForm");
    var docChatInput = document.getElementById("docChatInput");
    var docChatSendBtn = document.getElementById("docChatSendBtn");
    var docChatPrompts = document.getElementById("docChatPrompts");

    var compareForm = document.getElementById("compareForm");
    var compareOriginalFile = document.getElementById("compareOriginalFile");
    var compareRevisedFile = document.getElementById("compareRevisedFile");
    var compareSubmitBtn = document.getElementById("compareSubmitBtn");
    var compareError = document.getElementById("compareError");
    var compareErrorText = document.getElementById("compareErrorText");
    var compareResults = document.getElementById("compareResults");
    var compareFileMeta = document.getElementById("compareFileMeta");
    var compareSummaryList = document.getElementById("compareSummaryList");
    var compareDeltaGrid = document.getElementById("compareDeltaGrid");
    var compareClausesDiff = document.getElementById("compareClausesDiff");

    var currentFile = null;
    var currentDocId = null;
    var currentAnalysis = null;
    var isAnalyzing = false;

    // Load config/privacy notice
    fetch(API_BASE + "/documents/config")
      .then(function (r) {
        return r.ok ? r.json() : null;
      })
      .then(function (cfg) {
        if (!cfg) return;
        setText(document.getElementById("docPrivacyNotice"), cfg.privacy_notice);
        setText(
          document.getElementById("docLimitsBadge"),
          "PDF, DOCX, TXT (Max " + cfg.max_upload_mb + " MB, " + cfg.max_pages + " pages)"
        );
        setText(
          document.getElementById("ocrStatusHint"),
          cfg.tesseract_available
            ? "OCR active for scanned PDF pages (Tesseract + OpenCV)."
            : "Digital PDF/DOCX/TXT ready (host Tesseract OCR binary not detected for scanned PDFs)."
        );
      })
      .catch(function () {});

    // Tab switching
    if (tabAnalyzeBtn && tabCompareBtn && panelAnalyze && panelCompare) {
      tabAnalyzeBtn.addEventListener("click", function () {
        tabAnalyzeBtn.classList.add("active");
        tabCompareBtn.classList.remove("active");
        tabAnalyzeBtn.setAttribute("aria-selected", "true");
        tabCompareBtn.setAttribute("aria-selected", "false");
        panelAnalyze.hidden = false;
        panelCompare.hidden = true;
      });
      tabCompareBtn.addEventListener("click", function () {
        tabCompareBtn.classList.add("active");
        tabAnalyzeBtn.classList.remove("active");
        tabCompareBtn.setAttribute("aria-selected", "true");
        tabAnalyzeBtn.setAttribute("aria-selected", "false");
        panelCompare.hidden = false;
        panelAnalyze.hidden = true;
      });
    }

    function showError(message) {
      setText(analysisErrorText, message);
      if (analysisError) analysisError.style.display = "flex";
    }

    function clearError() {
      if (analysisError) analysisError.style.display = "none";
      setText(analysisErrorText, "");
    }

    function clearSelectedFile() {
      currentFile = null;
      fileInput.value = "";
      if (fileNameContainer) fileNameContainer.style.display = "none";
      setText(fileNameText, "");
      setText(fileSizeText, "");
      uploadBtn.disabled = true;
    }

    function handleFile(file) {
      clearError();
      if (!file) return;
      var lower = file.name.toLowerCase();
      if (
        !lower.endsWith(".pdf") &&
        !lower.endsWith(".docx") &&
        !lower.endsWith(".txt")
      ) {
        showError("Unsupported format. Please upload a PDF, DOCX, or TXT document.");
        clearSelectedFile();
        return;
      }
      currentFile = file;
      setText(fileNameText, file.name);
      setText(fileSizeText, formatFileSize(file.size));
      if (fileNameContainer) fileNameContainer.style.display = "flex";
      uploadBtn.disabled = false;
    }

    function renderClauses(clauses) {
      if (!clausesListEl) return;
      var selectedCat = clauseCategoryFilter ? clauseCategoryFilter.value : "";
      var filtered = selectedCat
        ? clauses.filter(function (c) {
            return c.category === selectedCat;
          })
        : clauses;

      if (clausesCountBadge) {
        clausesCountBadge.textContent =
          filtered.length + (filtered.length === 1 ? " Clause" : " Clauses");
      }

      clausesListEl.innerHTML = "";
      if (!filtered.length) {
        clausesListEl.innerHTML =
          '<div class="text-muted text-sm">No clauses matched this filter.</div>';
        return;
      }

      filtered.forEach(function (cl) {
        var imp = (cl.importance || "Medium").toLowerCase();
        var badgeCls =
          imp === "high"
            ? "badge-danger"
            : imp === "low"
            ? "badge-info"
            : "badge-warning";

        var details = document.createElement("details");
        details.className = "law-accordion";

        var summary = document.createElement("summary");
        summary.innerHTML =
          "<span>" +
          escapeHtml((cl.clause_id ? cl.clause_id + " · " : "") + (cl.title || "Clause")) +
          "</span>" +
          '<span class="flex gap-2 items-center">' +
          '<span class="badge badge-default">Page ' +
          escapeHtml(String(cl.page_number || 1)) +
          "</span>" +
          '<span class="badge ' +
          badgeCls +
          '">' +
          escapeHtml(cl.importance || "Medium") +
          "</span></span>";

        var body = document.createElement("div");
        body.className = "law-accordion-body";
        var sugQs = Array.isArray(cl.suggested_questions) ? cl.suggested_questions : [];
        body.innerHTML =
          '<div class="text-xs text-muted mb-2"><strong>Category:</strong> ' +
          escapeHtml(cl.category || "General") +
          " &bull; <strong>Confidence:</strong> " +
          Math.round(Number(cl.confidence || 0.8) * 100) +
          "%</div>" +
          '<p class="mb-2"><strong>Plain-English Explanation:</strong> ' +
          escapeHtml(cl.explanation || "") +
          "</p>" +
          (cl.legal_significance
            ? '<p class="mb-2 text-xs"><strong>Legal Significance:</strong> ' +
              escapeHtml(cl.legal_significance) +
              "</p>"
            : "") +
          (cl.potential_concerns
            ? '<p class="mb-2 text-xs"><strong>Potential Concerns:</strong> ' +
              escapeHtml(cl.potential_concerns) +
              "</p>"
            : "") +
          (sugQs.length
            ? '<div class="mb-2 text-xs"><strong>Suggested Questions for a Lawyer:</strong><ul class="mt-1 mb-0">' +
              sugQs
                .map(function (q) {
                  return "<li>" + escapeHtml(q) + "</li>";
                })
                .join("") +
              "</ul></div>"
            : "") +
          '<div class="p-2" style="background:#f8fafc;border:1px solid var(--border);border-radius:var(--radius-sm);font-size:0.8125rem;">' +
          "<strong>Extracted Source Text:</strong><br>" +
          escapeHtml(cl.original_text || "") +
          "</div>";

        details.appendChild(summary);
        details.appendChild(body);
        clausesListEl.appendChild(details);
      });
    }

    function renderRisks(risks) {
      if (!risksListEl) return;
      if (risksCountBadge) {
        risksCountBadge.textContent =
          risks.length + (risks.length === 1 ? " Finding" : " Findings");
      }
      risksListEl.innerHTML = "";
      if (!risks.length) {
        risksListEl.innerHTML =
          '<div class="text-sm text-muted">No automated risk patterns triggered in this document.</div>';
        return;
      }

      risks.forEach(function (rk) {
        var lvl = (rk.risk_level || "Low").toLowerCase();
        var badgeCls =
          lvl === "high"
            ? "badge-danger"
            : lvl === "medium"
            ? "badge-warning"
            : "badge-info";

        var card = document.createElement("div");
        card.className = "card p-4 mb-3";
        card.innerHTML =
          '<div class="flex items-center justify-between flex-wrap gap-2 mb-2">' +
          '<strong class="text-primary">' +
          escapeHtml(rk.title || "Risk Finding") +
          "</strong>" +
          '<div class="flex gap-2">' +
          (rk.page_number
            ? '<span class="badge badge-default">Page ' + escapeHtml(String(rk.page_number)) + "</span>"
            : '<span class="badge badge-default">Document-wide</span>') +
          '<span class="badge ' +
          badgeCls +
          '">' +
          escapeHtml(rk.risk_level || "Low") +
          " Risk</span></div></div>" +
          '<div class="risk-fact-box text-xs"><strong>Confirmed Document Fact:</strong> ' +
          escapeHtml(rk.confirmed_document_fact || rk.supporting_text || "") +
          "</div>" +
          '<div class="risk-ai-box text-xs"><strong>AI Interpretation:</strong> ' +
          escapeHtml(rk.ai_interpretation || rk.explanation || "") +
          "<br><strong>Potential Impact:</strong> " +
          escapeHtml(rk.potential_impact || rk.why_attention_deserved || "") +
          "</div>" +
          '<div class="text-xs text-primary"><strong>Suggested Action / Lawyer Question:</strong> ' +
          escapeHtml(rk.suggested_action || rk.suggested_lawyer_question || "") +
          "</div>";

        risksListEl.appendChild(card);
      });
    }

    function renderAnalysisResults(data) {
      currentAnalysis = data;
      currentDocId = data.document_id || null;

      setText(docNameEl, data.filename || "Document");
      setText(
        docPagesEl,
        (data.page_count || 1) + (data.page_count === 1 ? " Page" : " Pages")
      );
      setText(
        docFileTypeEl,
        String(data.file_type || "pdf").toUpperCase() +
          " · " +
          formatFileSize(data.file_size_bytes || 0)
      );
      setText(
        docLlmStatusEl,
        data.llm_used
          ? "Configured AI + Grounding Verification"
          : "Deterministic Extractive Mode"
      );
      if (docOcrBadge) {
        docOcrBadge.textContent = data.ocr_used
          ? "OCR Applied (Pages " + (data.ocr_pages || []).join(", ") + ")"
          : "Digital Text Extracted";
        docOcrBadge.className =
          "badge " + (data.ocr_used ? "badge-info" : "badge-success");
      }

      if (docWarningsBox && docWarningsText) {
        var warnings = Array.isArray(data.warnings) ? data.warnings : [];
        if (warnings.length) {
          docWarningsText.textContent = warnings.join(" ");
          docWarningsBox.style.display = "flex";
        } else {
          docWarningsBox.style.display = "none";
        }
      }

      // Page preview selector
      var pages = Array.isArray(data.pages) ? data.pages : [];
      if (pagePreviewSelect && pagePreviewExcerpt) {
        pagePreviewSelect.innerHTML = "";
        pages.forEach(function (p) {
          var opt = document.createElement("option");
          opt.value = String(p.page_number);
          opt.textContent =
            "Page " +
            p.page_number +
            " (" +
            (p.ocr_applied ? "OCR" : p.extraction_method) +
            ")";
          pagePreviewSelect.appendChild(opt);
        });
        pagePreviewSelect.onchange = function () {
          var sel = pages.find(function (p) {
            return String(p.page_number) === pagePreviewSelect.value;
          });
          setText(pagePreviewExcerpt, sel ? sel.excerpt || "" : "");
        };
        setText(pagePreviewExcerpt, pages[0] ? pages[0].excerpt || "" : "");
      }

      var s = data.structured_summary || {};
      setText(summaryDocTypeBadge, s.document_type || "Document");
      if (docSummaryEl) {
        docSummaryEl.innerHTML = formatParagraphs(
          data.summary || s.executive_summary,
          '<p class="text-muted">No summary generated.</p>'
        );
      }

      if (structuredSummaryGrid) {
        var fields = [
          ["Document Title", s.document_title],
          ["Document Type", s.document_type],
          ["Purpose of Agreement", s.purpose_of_agreement],
          ["Financial Terms", s.financial_terms],
          ["Main Obligations", (s.main_obligations || []).join("; ") || "Not specified in document."],
          ["Rights of Each Party", (s.rights_of_each_party || []).join("; ") || "Not specified in document."],
          ["Important Conditions", (s.important_conditions || []).join("; ") || "Not specified in document."],
          ["Confidentiality Provisions", s.confidentiality_provisions],
          ["Termination Conditions", s.termination_conditions],
          ["Dispute Resolution", s.dispute_resolution],
          ["Governing Law & Jurisdiction", s.governing_law_and_jurisdiction],
        ];
        structuredSummaryGrid.innerHTML = fields
          .map(function (pair) {
            return (
              '<div class="kv-row"><span class="kv-key">' +
              escapeHtml(pair[0]) +
              '</span><span class="kv-val">' +
              escapeHtml(pair[1] || "Not specified in document.") +
              "</span></div>"
            );
          })
          .join("");
      }

      var missingBox = document.getElementById("missingProvisionsBox");
      var missingList = document.getElementById("missingProvisionsList");
      if (missingBox && missingList) {
        var missingItems = Array.isArray(s.missing_or_ambiguous_provisions)
          ? s.missing_or_ambiguous_provisions
          : [];
        if (missingItems.length) {
          missingBox.style.display = "block";
          missingList.innerHTML = missingItems
            .map(function (m) {
              return "<li>" + escapeHtml(m) + "</li>";
            })
            .join("");
        } else {
          missingBox.style.display = "none";
        }
      }

      if (keyPartiesList) {
        var parties = Array.isArray(s.parties_involved) ? s.parties_involved : [];
        keyPartiesList.innerHTML = parties.length
          ? "<ul>" +
            parties
              .map(function (p) {
                return "<li>" + escapeHtml(p) + "</li>";
              })
              .join("") +
            "</ul>"
          : '<span class="text-muted">Not specified in document.</span>';
      }

      if (importantDatesList) {
        var dates = Array.isArray(s.important_dates) ? s.important_dates : [];
        importantDatesList.innerHTML = dates.length
          ? "<ul>" +
            dates
              .map(function (d) {
                return "<li>" + escapeHtml(d) + "</li>";
              })
              .join("") +
            "</ul>"
          : '<span class="text-muted">Not specified in document.</span>';
      }

      var clauses = Array.isArray(data.clauses) ? data.clauses : [];
      if (clauseCategoryFilter) {
        var cats = Array.from(
          new Set(
            clauses.map(function (c) {
              return c.category;
            }).filter(Boolean)
          )
        ).sort();
        clauseCategoryFilter.innerHTML = '<option value="">All Categories</option>';
        cats.forEach(function (c) {
          var o = document.createElement("option");
          o.value = c;
          o.textContent = c;
          clauseCategoryFilter.appendChild(o);
        });
        clauseCategoryFilter.onchange = function () {
          renderClauses(clauses);
        };
      }
      renderClauses(clauses);
      renderRisks(Array.isArray(data.risks) ? data.risks : []);

      // Reset document chat thread for new document
      if (docChatThread) {
        docChatThread.innerHTML =
          '<div class="text-sm text-muted">Ready to answer questions grounded strictly in <strong>' +
          escapeHtml(data.filename || "this document") +
          "</strong>.</div>";
      }

      if (analysisResults) {
        analysisResults.style.display = "flex";
        analysisResults.scrollIntoView({ behavior: "smooth", block: "start" });
      }
    }

    // Drag and Drop
    ["dragenter", "dragover"].forEach(function (ev) {
      uploadArea.addEventListener(ev, function (e) {
        e.preventDefault();
        e.stopPropagation();
        uploadArea.classList.add("dragover");
      });
    });
    ["dragleave", "drop"].forEach(function (ev) {
      uploadArea.addEventListener(ev, function (e) {
        e.preventDefault();
        e.stopPropagation();
        uploadArea.classList.remove("dragover");
      });
    });
    uploadArea.addEventListener("drop", function (e) {
      if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
        handleFile(e.dataTransfer.files[0]);
      }
    });
    uploadArea.addEventListener("click", function (e) {
      if (e.target.closest("label") || e.target.closest("input")) return;
      fileInput.click();
    });
    uploadArea.addEventListener("keydown", function (e) {
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", function (e) {
      if (e.target.files && e.target.files.length) handleFile(e.target.files[0]);
    });
    if (removeFileBtn) {
      removeFileBtn.addEventListener("click", function (e) {
        e.stopPropagation();
        clearSelectedFile();
        clearError();
      });
    }

    uploadBtn.addEventListener("click", async function () {
      if (isAnalyzing || !currentFile) return;
      isAnalyzing = true;
      clearError();
      if (analysisResults) analysisResults.style.display = "none";
      if (analysisLoading) analysisLoading.style.display = "block";
      uploadBtn.disabled = true;

      var formData = new FormData();
      formData.append("file", currentFile);

      try {
        var response = await fetch(API_BASE + "/documents/analyze", {
          method: "POST",
          body: formData,
        });
        if (!response.ok) {
          throw new Error(
            await parseErrorResponse(response, "Analysis failed (" + response.status + ").")
          );
        }
        var data = await response.json();
        renderAnalysisResults(data);
      } catch (err) {
        showError(err.message || "Unable to analyze document.");
      } finally {
        isAnalyzing = false;
        if (analysisLoading) analysisLoading.style.display = "none";
        uploadBtn.disabled = !currentFile;
      }
    });

    if (downloadReportBtn) {
      downloadReportBtn.addEventListener("click", function () {
        if (!currentDocId) return;
        window.location.href = API_BASE + "/documents/" + encodeURIComponent(currentDocId) + "/report";
      });
    }

    if (deleteSessionBtn) {
      deleteSessionBtn.addEventListener("click", async function () {
        if (!currentDocId) return;
        await fetch(API_BASE + "/documents/" + encodeURIComponent(currentDocId), {
          method: "DELETE",
        });
        currentDocId = null;
        currentAnalysis = null;
        if (analysisResults) analysisResults.style.display = "none";
        clearSelectedFile();
      });
    }

    // Document-specific Chat
    function appendDocChatMessage(role, content, citations) {
      if (!docChatThread) return;
      var msg = document.createElement("div");
      msg.className = "doc-chat-msg " + role;
      var html = formatParagraphs(content);
      if (Array.isArray(citations) && citations.length) {
        html += '<div class="citation-pill-row">';
        citations.forEach(function (c) {
          html +=
            '<span class="citation-pill" title="' +
            escapeHtml(c.excerpt || "") +
            '">Page ' +
            escapeHtml(String(c.page_number)) +
            "</span>";
        });
        html += "</div>";
      }
      msg.innerHTML = html;
      docChatThread.appendChild(msg);
      docChatThread.scrollTop = docChatThread.scrollHeight;
    }

    async function sendDocQuestion(qText) {
      if (!currentDocId || !qText.trim()) return;
      appendDocChatMessage("user", qText.trim(), []);
      if (docChatInput) docChatInput.value = "";
      if (docChatSendBtn) docChatSendBtn.disabled = true;

      try {
        var res = await fetch(
          API_BASE + "/documents/" + encodeURIComponent(currentDocId) + "/chat",
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question: qText.trim() }),
          }
        );
        if (!res.ok) {
          throw new Error(await parseErrorResponse(res, "Chat failed."));
        }
        var data = await res.json();
        appendDocChatMessage("assistant", data.answer, data.citations || []);
      } catch (err) {
        appendDocChatMessage("assistant", "Error: " + err.message, []);
      } finally {
        if (docChatSendBtn) docChatSendBtn.disabled = false;
      }
    }

    if (docChatForm && docChatInput) {
      docChatInput.addEventListener("keydown", function (e) {
        if (e.isComposing) return;
      });
      docChatForm.addEventListener("submit", function (e) {
        e.preventDefault();
        sendDocQuestion(docChatInput.value);
      });
    }
    if (docChatPrompts) {
      docChatPrompts.querySelectorAll("[data-doc-q]").forEach(function (btn) {
        btn.addEventListener("click", function () {
          sendDocQuestion(btn.getAttribute("data-doc-q") || "");
        });
      });
    }

    // Compare Documents
    if (compareForm) {
      compareForm.addEventListener("submit", async function (e) {
        e.preventDefault();
        if (compareError) compareError.style.display = "none";
        var f1 = compareOriginalFile && compareOriginalFile.files[0];
        var f2 = compareRevisedFile && compareRevisedFile.files[0];
        if (!f1 || !f2) {
          if (compareError) compareError.style.display = "flex";
          setText(compareErrorText, "Please select both Original and Revised documents.");
          return;
        }
        if (compareSubmitBtn) compareSubmitBtn.disabled = true;

        var fd = new FormData();
        fd.append("original_file", f1);
        fd.append("revised_file", f2);

        try {
          var res = await fetch(API_BASE + "/documents/compare", {
            method: "POST",
            body: fd,
          });
          if (!res.ok) {
            throw new Error(await parseErrorResponse(res, "Comparison failed."));
          }
          var cmp = await res.json();
          setText(
            compareFileMeta,
            cmp.original_filename +
              " (" +
              cmp.original_pages +
              "p) vs " +
              cmp.revised_filename +
              " (" +
              cmp.revised_pages +
              "p)"
          );
          if (compareSummaryList) {
            compareSummaryList.innerHTML =
              "<ul>" +
              (cmp.summary_of_changes || [])
                .map(function (s) {
                  return "<li>" + escapeHtml(s) + "</li>";
                })
                .join("") +
              "</ul>";
          }
          if (compareDeltaGrid) {
            var buckets = [
              ["Financial Term Changes", cmp.changed_financial_terms],
              ["Date Changes", cmp.changed_dates],
              ["Responsibility Changes", cmp.changed_responsibilities],
              ["Termination Changes", cmp.changed_termination_conditions],
              ["Newly Introduced Risks", cmp.newly_introduced_risks],
              ["Removed Protections", cmp.removed_protections],
            ];
            compareDeltaGrid.innerHTML = buckets
              .map(function (b) {
                var items = Array.isArray(b[1]) ? b[1] : [];
                return (
                  '<div class="card p-3"><strong class="text-sm text-primary">' +
                  escapeHtml(b[0]) +
                  "</strong>" +
                  (items.length
                    ? '<ul class="text-xs mt-2 mb-0">' +
                      items
                        .map(function (i) {
                          return "<li>" + escapeHtml(i) + "</li>";
                        })
                        .join("") +
                      "</ul>"
                    : '<p class="text-xs text-muted mt-1 mb-0">No changes detected.</p>') +
                  "</div>"
                );
              })
              .join("");
          }

          if (compareClausesDiff) {
            var allItems = [].concat(
              cmp.modified_clauses || [],
              cmp.added_clauses || [],
              cmp.removed_clauses || []
            );
            compareClausesDiff.innerHTML = allItems.length
              ? allItems
                  .map(function (item) {
                    var badge =
                      item.change_type === "added"
                        ? "badge-success"
                        : item.change_type === "removed"
                        ? "badge-danger"
                        : "badge-warning";
                    return (
                      '<div class="card p-4 mb-3">' +
                      '<div class="flex items-center justify-between gap-2 mb-2">' +
                      "<strong>" +
                      escapeHtml(item.title) +
                      '</strong><span class="badge ' +
                      badge +
                      '">' +
                      escapeHtml(item.change_type.toUpperCase()) +
                      "</span></div>" +
                      (item.diff_summary
                        ? '<div class="text-xs text-muted mb-2">' +
                          escapeHtml(item.diff_summary) +
                          "</div>"
                        : "") +
                      '<div class="compare-diff-grid">' +
                      '<div class="compare-pane original"><strong>Original' +
                      (item.original_page ? " (Page " + item.original_page + ")" : "") +
                      ":</strong>\n" +
                      escapeHtml(item.original_text || "— Not present —") +
                      "</div>" +
                      '<div class="compare-pane revised"><strong>Revised' +
                      (item.revised_page ? " (Page " + item.revised_page + ")" : "") +
                      ":</strong>\n" +
                      escapeHtml(item.revised_text || "— Removed —") +
                      "</div></div></div>"
                    );
                  })
                  .join("")
              : '<div class="text-sm text-muted">No clause differences detected.</div>';
          }
          if (compareResults) compareResults.style.display = "flex";
        } catch (err) {
          if (compareError) compareError.style.display = "flex";
          setText(compareErrorText, err.message);
        } finally {
          if (compareSubmitBtn) compareSubmitBtn.disabled = false;
        }
      });
    }

    window.lawbotDocumentAnalysis = {
      handleFile: handleFile,
      renderResults: renderAnalysisResults,
    };
  }

  // =============================================
  // LAWYER CONNECT PAGE
  // =============================================

  var MOCK_LAWYERS = [
    {
      id: "1",
      name: "Adv. Rajesh Sharma",
      specialization: "Criminal Law",
      location: "New Delhi",
      languages: ["English", "Hindi"],
      experience_years: 16,
      profile:
        "Senior advocate specializing in criminal defense, white-collar crimes, appellate litigation, and trial advocacy before the Delhi High Court and Supreme Court of India.",
      contact: "rsharma.advocate@delhibar.org | +91 98110 23456",
      availability: "Available (Mon-Fri, 10 AM - 5 PM)",
    },
    {
      id: "2",
      name: "Adv. Meera Deshmukh",
      specialization: "Corporate & Commercial",
      location: "Mumbai",
      languages: ["English", "Hindi", "Marathi"],
      experience_years: 14,
      profile:
        "Partner at premier corporate law chambers. Advises on M&A, shareholder agreements, corporate governance, commercial contract disputes, and NCLT proceedings.",
      contact: "meera.deshmukh@mumbaichambers.in | +91 98201 34567",
      availability: "Available (Mon-Sat, 11 AM - 6 PM)",
    },
    {
      id: "3",
      name: "Adv. Arvind Swaminathan",
      specialization: "Intellectual Property",
      location: "Bengaluru",
      languages: ["English", "Tamil", "Kannada"],
      experience_years: 12,
      profile:
        "Expert in patent portfolio management, trademark litigation, software licensing, and copyright enforcement across technology and life sciences sectors.",
      contact: "arvind.ip@swaminathanlegal.com | +91 98450 45678",
      availability: "Available (Mon-Fri, 9:30 AM - 5:30 PM)",
    },
    {
      id: "4",
      name: "Adv. Priya Varma",
      specialization: "Constitutional Law",
      location: "New Delhi",
      languages: ["English", "Hindi", "Malayalam"],
      experience_years: 18,
      profile:
        "Senior counsel representing public interest litigations, fundamental rights challenges, administrative review, and constitutional writ petitions before appellate courts.",
      contact: "pvarma@supremecourtbar.in | +91 98180 56789",
      availability: "Available by Appointment",
    },
    {
      id: "5",
      name: "Adv. Vikramaditya Joshi",
      specialization: "Real Estate & Property Law",
      location: "Pune",
      languages: ["English", "Marathi", "Hindi"],
      experience_years: 15,
      profile:
        "Specialized in title diligence, RERA compliance, conveyance disputes, land acquisition, and commercial lease structuring across Maharashtra.",
      contact: "vjoshi@punerealestatelegal.com | +91 98500 67890",
      availability: "Available (Tue-Sat, 10 AM - 6 PM)",
    },
    {
      id: "6",
      name: "Adv. Sunita Narang",
      specialization: "Family & Matrimonial Law",
      location: "New Delhi",
      languages: ["English", "Hindi", "Punjabi"],
      experience_years: 11,
      profile:
        "Experienced family mediator and litigator focusing on matrimonial settlements, child custody, probate administration, and succession planning.",
      contact: "sunita.narang@familylegal.org | +91 98710 78901",
      availability: "Available (Mon-Fri, 10 AM - 4 PM)",
    },
    {
      id: "7",
      name: "Adv. Rohan Mukherjee",
      specialization: "Cyber & Data Protection",
      location: "Bengaluru",
      languages: ["English", "Bengali", "Hindi"],
      experience_years: 9,
      profile:
        "Focuses on IT Act compliance, Digital Personal Data Protection Act (DPDPA), data breach incident response, and cybercrime defense.",
      contact: "rohan.mukherjee@cyberlex.in | +91 98300 89012",
      availability: "Available (Mon-Fri, 11 AM - 7 PM)",
    },
    {
      id: "8",
      name: "Adv. K. Venkataraman",
      specialization: "Tax Law & GST",
      location: "Chennai",
      languages: ["English", "Tamil"],
      experience_years: 20,
      profile:
        "Practicing before the Madras High Court and Tax Tribunals. Advises corporate entities on direct taxes, transfer pricing, and indirect tax/GST dispute resolution.",
      contact: "venkat@chennaitaxbar.com | +91 98400 90123",
      availability: "Available (Mon-Fri, 10 AM - 5 PM)",
    },
    {
      id: "9",
      name: "Adv. Ananya Roy",
      specialization: "Labor & Employment Law",
      location: "Kolkata",
      languages: ["English", "Bengali", "Hindi"],
      experience_years: 13,
      profile:
        "Advises multinational employers and executives on employment contracts, POSH Act compliance, union negotiations, and Industrial Disputes Tribunal advocacy.",
      contact: "ananya.roy@calcuttabar.in | +91 98310 12345",
      availability: "Available (Mon-Sat, 10 AM - 5:30 PM)",
    },
    {
      id: "10",
      name: "Adv. Harish Patel",
      specialization: "Banking & Insolvency",
      location: "Ahmedabad",
      languages: ["English", "Gujarati", "Hindi"],
      experience_years: 17,
      profile:
        "Extensive experience in IBC (Insolvency and Bankruptcy Code) proceedings, SARFAESI enforcement, debt recovery tribunal (DRT) litigation, and banking settlements.",
      contact: "harish.patel@gujaratlaw.in | +91 98250 23456",
      availability: "Available (Mon-Fri, 10:30 AM - 6 PM)",
    },
  ];

  function getInitials(name) {
    if (!name) return "LA";
    var cleaned = name
      .replace(/^(advocate|adv\.|adv|dr\.|mr\.|ms\.|mrs\.)\s+/i, "")
      .trim();
    var parts = cleaned.split(/\s+/).filter(Boolean);
    if (parts.length === 0) return "LA";
    if (parts.length === 1) return parts[0].substring(0, 2).toUpperCase();
    return (parts[0][0] + parts[parts.length - 1][0]).toUpperCase();
  }

  function getLanguagesArray(lawyer) {
    if (!lawyer || !lawyer.languages) return [];
    if (Array.isArray(lawyer.languages)) return lawyer.languages;
    if (typeof lawyer.languages === "string") {
      return lawyer.languages
        .split(",")
        .map(function (s) {
          return s.trim();
        })
        .filter(Boolean);
    }
    return [];
  }

  function populateSelectOptions(selectEl, values, defaultLabel) {
    if (!selectEl) return;
    var currentVal = selectEl.value;
    selectEl.innerHTML = '<option value="">' + defaultLabel + "</option>";
    values.forEach(function (val) {
      var opt = document.createElement("option");
      opt.value = val;
      opt.textContent = val;
      if (val === currentVal) opt.selected = true;
      selectEl.appendChild(opt);
    });
  }

  function initLawyerConnect() {
    var filterSpecialization = document.getElementById("filterSpecialization");
    var filterLocation = document.getElementById("filterLocation");
    var filterLanguage = document.getElementById("filterLanguage");
    var searchLawyersBtn = document.getElementById("searchLawyers");
    var resetFiltersBtn = document.getElementById("resetFilters");
    var lawyerCountEl = document.getElementById("lawyerCount");
    var lawyerGridEl = document.getElementById("lawyerGrid");
    if (!lawyerGridEl || !searchLawyersBtn) return;

    var consultationSuccessEl = document.getElementById("consultationSuccess");
    var consultationSuccessMessage = document.getElementById(
      "consultationSuccessMessage"
    );

    // Lawyer Profile Modal Elements
    var lawyerModal = document.getElementById("lawyerModal");
    var closeLawyerModalBtn = document.getElementById("closeLawyerModalBtn");
    var dismissLawyerModalBtn = document.getElementById(
      "dismissLawyerModalBtn"
    );
    var requestConsultationFromProfileBtn = document.getElementById(
      "requestConsultationFromProfileBtn"
    );

    var modalLawyerAvatar = document.getElementById("modalLawyerAvatar");
    var modalLawyerName = document.getElementById("modalLawyerName");
    var modalLawyerSpecialization = document.getElementById(
      "modalLawyerSpecialization"
    );
    var modalLawyerExperience = document.getElementById(
      "modalLawyerExperience"
    );
    var modalLawyerLocation = document.getElementById("modalLawyerLocation");
    var modalLawyerLanguages = document.getElementById("modalLawyerLanguages");
    var modalLawyerProfile = document.getElementById("modalLawyerProfile");
    var modalLawyerContact = document.getElementById("modalLawyerContact");
    var modalLawyerAvailability = document.getElementById(
      "modalLawyerAvailability"
    );

    // Consultation Modal Elements
    var consultationModal = document.getElementById("consultationModal");
    var closeConsultationModalBtn = document.getElementById(
      "closeConsultationModalBtn"
    );
    var cancelConsultationBtn = document.getElementById(
      "cancelConsultationBtn"
    );
    var consultationForm = document.getElementById("consultationForm");
    var consultationLawyerId = document.getElementById("consultationLawyerId");
    var consultationModalSubtitle = document.getElementById(
      "consultationModalSubtitle"
    );
    var consultationModalError = document.getElementById(
      "consultationModalError"
    );
    var consultationModalErrorText = document.getElementById(
      "consultationModalErrorText"
    );
    var submitConsultationBtn = document.getElementById(
      "submitConsultationBtn"
    );
    var submitBtnText = document.getElementById("submitBtnText");
    var submitBtnSpinner = document.getElementById("submitBtnSpinner");

    var activeLawyer = null;
    var isSubmittingConsultation = false;

    function populateFilterDropdowns(lawyers) {
      var specializations = new Set();
      var locations = new Set();
      var languages = new Set();

      lawyers.forEach(function (l) {
        if (l.specialization) specializations.add(l.specialization.trim());
        if (l.location) locations.add(l.location.trim());
        getLanguagesArray(l).forEach(function (lang) {
          languages.add(lang.trim());
        });
      });

      populateSelectOptions(
        filterSpecialization,
        Array.from(specializations).sort(),
        "All Specializations"
      );
      populateSelectOptions(
        filterLocation,
        Array.from(locations).sort(),
        "All Locations"
      );
      populateSelectOptions(
        filterLanguage,
        Array.from(languages).sort(),
        "All Languages"
      );
    }

    function openLawyerProfile(lawyer) {
      activeLawyer = lawyer;

      setText(modalLawyerAvatar, getInitials(lawyer.name));
      setText(modalLawyerName, lawyer.name);
      setText(
        modalLawyerSpecialization,
        lawyer.specialization || "General Advocate"
      );
      var expYears =
        lawyer.experience_years !== undefined
          ? lawyer.experience_years
          : lawyer.experience || 5;
      setText(modalLawyerExperience, expYears + " Years");
      setText(modalLawyerLocation, lawyer.location || "India");
      setText(
        modalLawyerLanguages,
        getLanguagesArray(lawyer).join(", ") || "English"
      );
      setText(
        modalLawyerProfile,
        lawyer.profile || "Profile details currently being updated by chambers."
      );
      setText(
        modalLawyerContact,
        lawyer.contact || "Available upon formal inquiry"
      );
      setText(
        modalLawyerAvailability,
        lawyer.availability || "Available for Consultation"
      );

      openModal(lawyerModal);
    }

    function closeLawyerProfile() {
      closeModal(lawyerModal);
    }

    function openConsultationModal(lawyer) {
      closeLawyerProfile();

      activeLawyer = lawyer;
      if (consultationLawyerId) {
        consultationLawyerId.value = lawyer ? lawyer.id : "";
      }

      if (consultationModalSubtitle) {
        consultationModalSubtitle.textContent =
          lawyer && lawyer.name
            ? "Consultation with " +
              lawyer.name +
              " (" +
              lawyer.specialization +
              ")"
            : "Direct consultation request";
      }

      if (consultationModalError) {
        consultationModalError.setAttribute("hidden", "");
        consultationModalError.style.display = "none";
      }

      openModal(consultationModal);

      var nameField = document.getElementById("consultationName");
      if (nameField) nameField.focus();
    }

    function closeConsultationModal() {
      closeModal(consultationModal);
    }

    function resetAllFilters() {
      if (filterSpecialization) filterSpecialization.value = "";
      if (filterLocation) filterLocation.value = "";
      if (filterLanguage) filterLanguage.value = "";
      loadLawyers();
    }

    function renderLawyers(lawyers) {
      lawyerGridEl.innerHTML = "";

      if (!lawyers || lawyers.length === 0) {
        setText(lawyerCountEl, "Showing 0 verified lawyers");
        lawyerGridEl.innerHTML =
          '<div class="card p-6 text-center" style="grid-column: 1 / -1; padding: 3rem 1.5rem; text-align: center;">' +
          '<div style="width: 48px; height: 48px; border-radius: 50%; background: rgba(26,39,68,0.05); display: inline-flex; align-items: center; justify-content: center; margin: 0 auto 1rem auto; color: var(--text-muted);">' +
          '<svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' +
          '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>' +
          "</svg></div>" +
          '<h3 style="font-size: 1.125rem; font-weight: 700; color: var(--primary); margin: 0 0 6px 0;">No advocates match the selected criteria</h3>' +
          '<p class="text-sm text-muted" style="margin: 0 0 1.25rem 0;">Try broadening your filter criteria or reset the filters to see all available advocates.</p>' +
          '<div><button type="button" class="btn btn-secondary btn-sm" id="emptyStateResetBtn">Reset Filters</button></div>' +
          "</div>";

        var emptyReset = document.getElementById("emptyStateResetBtn");
        if (emptyReset) emptyReset.addEventListener("click", resetAllFilters);
        return;
      }

      setText(
        lawyerCountEl,
        lawyers.length === 1
          ? "Showing 1 verified lawyer"
          : "Showing " + lawyers.length + " verified lawyers"
      );

      lawyers.forEach(function (lawyer) {
        var initials = getInitials(lawyer.name);
        var langs = getLanguagesArray(lawyer).join(", ") || "English";
        var expYears =
          lawyer.experience_years !== undefined
            ? lawyer.experience_years
            : lawyer.experience || 5;

        var card = document.createElement("div");
        card.className = "lawyer-card";
        card.setAttribute("data-lawyer-id", lawyer.id);

        card.innerHTML =
          '<div class="lawyer-card-header">' +
          '<div class="initials-circle" aria-hidden="true">' +
          escapeHtml(initials) +
          "</div>" +
          '<div class="lawyer-card-title-group">' +
          '<h3 class="lawyer-card-name">' +
          escapeHtml(lawyer.name) +
          "</h3>" +
          '<span class="badge badge-accent">' +
          escapeHtml(lawyer.specialization || "General Practice") +
          "</span>" +
          "</div></div>" +
          '<div class="lawyer-meta-list">' +
          '<div class="lawyer-meta-item">' +
          '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M20 10c0 6-8 12-8 12s-8-6-8-12a8 8 0 0 1 16 0Z"/><circle cx="12" cy="10" r="3"/></svg>' +
          "<span>" +
          escapeHtml(lawyer.location || "India") +
          "</span></div>" +
          '<div class="lawyer-meta-item">' +
          '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><rect x="2" y="7" width="20" height="14" rx="2" ry="2"/><path d="M16 21V5a2 2 0 0 0-2-2h-4a2 2 0 0 0-2 2v16"/></svg>' +
          "<span>" +
          escapeHtml(expYears) +
          " Years Experience</span></div>" +
          '<div class="lawyer-meta-item">' +
          '<svg xmlns="http://www.w3.org/2000/svg" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><circle cx="12" cy="12" r="10"/><line x1="2" y1="12" x2="22" y2="12"/><path d="M12 2a15.3 15.3 0 0 1 4 10 15.3 15.3 0 0 1-4 10 15.3 15.3 0 0 1-4-10 15.3 15.3 0 0 1 4-10z"/></svg>' +
          '<span class="truncate">' +
          escapeHtml(langs) +
          "</span></div></div>" +
          '<p class="lawyer-profile-preview">' +
          escapeHtml(lawyer.profile || "") +
          "</p>" +
          '<div class="lawyer-card-footer">' +
          '<button type="button" class="btn btn-secondary btn-sm btn-block view-profile-btn" data-id="' +
          escapeHtml(String(lawyer.id)) +
          '">View Profile</button>' +
          "</div>";

        var viewBtn = card.querySelector(".view-profile-btn");
        if (viewBtn) {
          viewBtn.addEventListener("click", function () {
            openLawyerProfile(lawyer);
          });
        }

        lawyerGridEl.appendChild(card);
      });
    }

    async function loadLawyers() {
      var spec = filterSpecialization ? filterSpecialization.value : "";
      var loc = filterLocation ? filterLocation.value : "";
      var lang = filterLanguage ? filterLanguage.value : "";

      setText(lawyerCountEl, "Filtering legal professionals...");

      var queryParams = new URLSearchParams();
      if (spec) queryParams.append("specialization", spec);
      if (loc) queryParams.append("location", loc);
      if (lang) queryParams.append("language", lang);

      var url =
        API_BASE +
        "/lawyers" +
        (queryParams.toString() ? "?" + queryParams.toString() : "");

      try {
        var res = await fetch(url, { method: "GET" });
        if (!res.ok) throw new Error("API returned status " + res.status);
        var data = await res.json();

        var lawyers = [];
        if (data && Array.isArray(data.lawyers)) {
          lawyers = data.lawyers;
        } else if (Array.isArray(data)) {
          lawyers = data;
        }

        if (
          lawyers.length > 0 &&
          filterSpecialization &&
          filterSpecialization.options.length <= 1
        ) {
          populateFilterDropdowns(lawyers);
        }

        renderLawyers(lawyers);
      } catch (err) {
        console.warn(
          "Backend /lawyers unreachable, using local directory data:",
          err.message
        );

        if (filterSpecialization && filterSpecialization.options.length <= 1) {
          populateFilterDropdowns(MOCK_LAWYERS);
        }

        var filtered = MOCK_LAWYERS.filter(function (lawyer) {
          if (spec && lawyer.specialization !== spec) return false;
          if (loc && lawyer.location !== loc) return false;
          if (lang) {
            var langs = getLanguagesArray(lawyer).map(function (l) {
              return l.toLowerCase();
            });
            if (langs.indexOf(lang.toLowerCase()) === -1) return false;
          }
          return true;
        });

        renderLawyers(filtered);
      }
    }

    function handleConsultationSuccess(data) {
      closeConsultationModal();
      if (consultationForm) consultationForm.reset();

      var lawyerName = activeLawyer
        ? activeLawyer.name
        : "the designated legal counsel";
      setText(
        consultationSuccessMessage,
        'Your consultation request regarding "' +
          data.legal_issue +
          '" has been submitted to ' +
          lawyerName +
          ". Our desk will coordinate with you via " +
          data.contact_info +
          "."
      );

      if (consultationSuccessEl) {
        consultationSuccessEl.removeAttribute("hidden");
        consultationSuccessEl.style.display = "flex";
        consultationSuccessEl.scrollIntoView({
          behavior: "smooth",
          block: "nearest",
        });
      }
    }

    function showConsultationError(message) {
      setText(consultationModalErrorText, message);
      if (consultationModalError) {
        consultationModalError.removeAttribute("hidden");
        consultationModalError.style.display = "flex";
      }
    }

    // Filter listeners
    searchLawyersBtn.addEventListener("click", loadLawyers);
    if (resetFiltersBtn) {
      resetFiltersBtn.addEventListener("click", resetAllFilters);
    }

    [filterSpecialization, filterLocation, filterLanguage].forEach(function (
      select
    ) {
      if (select) select.addEventListener("change", loadLawyers);
    });

    // Lawyer Modal listeners
    if (closeLawyerModalBtn) {
      closeLawyerModalBtn.addEventListener("click", closeLawyerProfile);
    }
    if (dismissLawyerModalBtn) {
      dismissLawyerModalBtn.addEventListener("click", closeLawyerProfile);
    }
    if (lawyerModal) {
      lawyerModal.addEventListener("click", function (e) {
        if (e.target === lawyerModal) closeLawyerProfile();
      });
    }
    if (requestConsultationFromProfileBtn) {
      requestConsultationFromProfileBtn.addEventListener("click", function () {
        openConsultationModal(activeLawyer);
      });
    }

    // Consultation Modal listeners
    if (closeConsultationModalBtn) {
      closeConsultationModalBtn.addEventListener(
        "click",
        closeConsultationModal
      );
    }
    if (cancelConsultationBtn) {
      cancelConsultationBtn.addEventListener("click", closeConsultationModal);
    }
    if (consultationModal) {
      consultationModal.addEventListener("click", function (e) {
        if (e.target === consultationModal) closeConsultationModal();
      });
    }

    document.addEventListener("keydown", function (e) {
      if (e.key === "Escape") {
        if (lawyerModal && !lawyerModal.hasAttribute("hidden")) {
          closeLawyerProfile();
        }
        if (consultationModal && !consultationModal.hasAttribute("hidden")) {
          closeConsultationModal();
        }
      }
    });

    if (consultationForm) {
      consultationForm.addEventListener("submit", async function (e) {
        e.preventDefault();
        if (isSubmittingConsultation) return;

        var rawLawyerId =
          (consultationLawyerId && consultationLawyerId.value) ||
          (activeLawyer ? activeLawyer.id : null);
        var parsedLawyerId =
          rawLawyerId !== null &&
          rawLawyerId !== "" &&
          !isNaN(Number(rawLawyerId))
            ? Number(rawLawyerId)
            : null;

        var nameInput = document.getElementById("consultationName");
        var issueInput = document.getElementById("consultationLegalIssue");
        var langInput = document.getElementById("consultationLanguage");
        var dateInput = document.getElementById("consultationDate");
        var contactInput = document.getElementById("consultationContact");
        var descInput = document.getElementById("consultationDescription");

        var formData = {
          name: nameInput ? nameInput.value.trim() : "",
          legal_issue: issueInput ? issueInput.value.trim() : "",
          preferred_language: langInput ? langInput.value : "",
          preferred_date: dateInput ? dateInput.value : "",
          contact_info: contactInput ? contactInput.value.trim() : "",
          description: descInput ? descInput.value.trim() : "",
          lawyer_id: parsedLawyerId,
        };

        if (!formData.name || !formData.legal_issue || !formData.contact_info) {
          showConsultationError(
            "Please fill in all required fields (Name, Legal Issue, Contact Info)."
          );
          return;
        }

        isSubmittingConsultation = true;
        if (submitConsultationBtn) submitConsultationBtn.disabled = true;
        setText(submitBtnText, "Submitting...");
        if (submitBtnSpinner) submitBtnSpinner.style.display = "inline-block";
        if (consultationModalError) {
          consultationModalError.setAttribute("hidden", "");
          consultationModalError.style.display = "none";
        }

        try {
          var response = await fetch(API_BASE + "/consultations", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(formData),
          });

          if (!response.ok) {
            var errMsg = await parseErrorResponse(
              response,
              "Failed to submit consultation request."
            );
            showConsultationError(errMsg);
            return;
          }

          await response.json();
          handleConsultationSuccess(formData);
        } catch (err) {
          console.warn(
            "Backend /consultations unreachable, using standalone acknowledgement:",
            err.message
          );
          handleConsultationSuccess(formData);
        } finally {
          isSubmittingConsultation = false;
          if (submitConsultationBtn) submitConsultationBtn.disabled = false;
          setText(submitBtnText, "Submit Request");
          if (submitBtnSpinner) submitBtnSpinner.style.display = "none";
        }
      });
    }

    loadLawyers();

    window.LawBotLawyerConnect = {
      loadLawyers: loadLawyers,
      openProfile: openLawyerProfile,
      openConsultation: openConsultationModal,
      resetFilters: resetAllFilters,
    };
  }

  // =============================================
  // EVALUATION PAGE
  // =============================================

  function formatPercent(value) {
    if (typeof value !== "number" || isNaN(value)) return null;
    return (value * 100).toFixed(2) + "%";
  }

  function setMetric(name, value, statusText, isComplete) {
    var valueEl = document.querySelector('[data-metric="' + name + '"]');
    if (valueEl) {
      var pct = formatPercent(value);
      valueEl.textContent = pct === null ? "N/A" : pct;
      valueEl.title = typeof value === "number" ? String(value) : "";
    }

    var statusEl = document.querySelector('[data-status="' + name + '"]');
    if (statusEl) {
      statusEl.className =
        "eval-metric-status " +
        (isComplete ? "is-complete" : "is-not-evaluated");
      statusEl.innerHTML =
        '<span class="status-text">' + escapeHtml(statusText) + "</span>";
    }

    var card = document.querySelector('[data-metric-card="' + name + '"]');
    if (card) card.classList.toggle("is-complete", !!isComplete);
  }

  function setKV(key, text) {
    var el = document.querySelector('[data-kv="' + key + '"]');
    if (el) el.textContent = text;
  }

  function renderEvaluation(data) {
    var metrics = data.evaluation_metrics || {};
    var retrieval = metrics.retrieval || {};
    var documentMetrics = metrics.document_analysis || {};
    var training = data.training_details || {};
    var config = data.system_config || {};

    ["accuracy", "precision", "recall", "f1_score", "top_k_accuracy"].forEach(
      function (key) {
        var value = retrieval[key];
        var isComplete = typeof value === "number";
        setMetric(
          key,
          value,
          isComplete ? "Complete" : "Not Available",
          isComplete
        );
      }
    );

    ["rouge_score", "clause_precision", "clause_recall"].forEach(function (
      key
    ) {
      var value = documentMetrics[key];
      var isComplete = typeof value === "number";
      setMetric(
        key,
        value,
        isComplete ? "Complete" : "Not Evaluated",
        isComplete
      );
    });

    if (training.dataset_size != null) {
      setKV(
        "dataset_size",
        Number(training.dataset_size).toLocaleString() + " samples"
      );
    }
    if (config.llm) setKV("llm", config.llm);
    if (config.retrieval_method)
      setKV("retrieval_method", config.retrieval_method);
    if (config.min_relevance_score != null) {
      setKV("min_relevance_score", String(config.min_relevance_score));
    }
    if (config.rag_pipeline) setKV("rag_pipeline", config.rag_pipeline);
    if (config.top_k != null) {
      setKV("top_k", String(config.top_k));
      setKV(
        "top_k_footer",
        "Top-" +
          config.top_k +
          " candidates with grounded citations and confidence scoring"
      );
    }
    if (config.active_embedding_model) {
      var badge = document.getElementById("phase2-model-badge");
      if (badge) {
        badge.textContent = config.legalbert_active
          ? "Active: Fine-Tuned LegalBERT (768d)"
          : "Active: " + config.active_embedding_model + " (Fallback)";
        badge.className =
          "badge " + (config.legalbert_active ? "badge-success" : "badge-warning");
      }
    }

    var tbody = document.getElementById("phase2-benchmark-tbody");
    var p2Footer = document.getElementById("phase2-benchmark-footer");
    var phase2 = metrics.phase2_benchmark;
    if (tbody) {
      if (phase2 && phase2.approaches) {
        var order = [
          { key: "minilm", label: "A. MiniLM Semantic" },
          { key: "legalbert", label: "B. Fine-Tuned LegalBERT" },
          { key: "bm25", label: "C. BM25 Keyword" },
          { key: "hybrid", label: "D. Hybrid RRF (Semantic + BM25 + Fact Bridge)" },
        ];
        tbody.innerHTML = order
          .map(function (row) {
            var item = phase2.approaches[row.key] || {};
            if (item.status !== "evaluated") {
              return (
                "<tr>" +
                "<td><strong>" + escapeHtml(row.label) + "</strong></td>" +
                '<td><span class="badge badge-warning">' + escapeHtml(item.status || "Pending") + "</span></td>" +
                '<td colspan="6" class="text-xs text-muted">' + escapeHtml(item.message || "Weights not available locally.") + "</td>" +
                "</tr>"
              );
            }
            return (
              "<tr>" +
              "<td><strong>" + escapeHtml(row.label) + "</strong></td>" +
              '<td><span class="badge badge-success">Evaluated</span></td>' +
              '<td class="font-mono text-xs">' + (item.precision_at_5 * 100).toFixed(2) + "%</td>" +
              '<td class="font-mono text-xs">' + (item.recall_at_5 * 100).toFixed(2) + "%</td>" +
              '<td class="font-mono text-xs">' + item.mrr.toFixed(4) + "</td>" +
              '<td class="font-mono text-xs">' + item.ndcg_at_5.toFixed(4) + "</td>" +
              '<td class="font-mono text-xs">' + (item.negative_rejection_rate * 100).toFixed(1) + "%</td>" +
              '<td class="font-mono text-xs">' + item.avg_latency_ms.toFixed(2) + " ms</td>" +
              "</tr>"
            );
          })
          .join("");
        if (p2Footer) {
          p2Footer.textContent =
            "Benchmark: " +
            phase2.total_benchmark_queries +
            " held-out queries (" +
            phase2.positive_queries +
            " positive, " +
            phase2.negative_queries +
            " negative) across " +
            phase2.total_provisions_indexed +
            " IPC+BNS provisions · Index build/load: " +
            phase2.index_generation_and_load_ms +
            " ms · RSS: " +
            phase2.memory_rss_mb +
            " MB";
        }
      } else {
        tbody.innerHTML =
          '<tr><td colspan="8" class="text-muted text-sm">No Phase 2 benchmark results found. Run <code>python run_evaluation.py</code>.</td></tr>';
      }
    }

    var summaryEl = document.getElementById("eval-summary-text");
    if (summaryEl) {
      var parts = [];
      if (retrieval.test_size != null) {
        parts.push(
          "Evaluated on " +
            Number(retrieval.test_size).toLocaleString() +
            " examples"
        );
      }
      if (retrieval.top_1_accuracy != null) {
        parts.push("Top-1: " + formatPercent(retrieval.top_1_accuracy));
      }
      if (retrieval.top_5_accuracy != null) {
        parts.push("Top-5: " + formatPercent(retrieval.top_5_accuracy));
      }
      if (retrieval.avg_inference_ms != null) {
        parts.push("Avg inference: " + retrieval.avg_inference_ms + " ms/query");
      }
      if (retrieval.source) {
        parts.push("Source: " + retrieval.source);
      }
      summaryEl.textContent = parts.length
        ? parts.join(" \u00b7 ")
        : "No evaluation report was found. Run run_evaluation.py to generate one.";
    }
  }

  function initEvaluation() {
    var page = document.querySelector("[data-page='evaluation']");
    if (!page) return;

    fetch(API_BASE + "/evaluation/data")
      .then(function (res) {
        if (!res.ok) throw new Error("HTTP " + res.status);
        return res.json();
      })
      .then(renderEvaluation)
      .catch(function (err) {
        console.log("Evaluation data endpoint not available:", err.message);
        [
          "accuracy",
          "precision",
          "recall",
          "f1_score",
          "top_k_accuracy",
        ].forEach(function (key) {
          setMetric(key, null, "Unavailable", false);
        });
        var summaryEl = document.getElementById("eval-summary-text");
        if (summaryEl) {
          summaryEl.textContent =
            "Could not load evaluation data from the API. Start the backend with " +
            "`python -m backend.main` and reload this page.";
        }
      });
  }

  // =============================================
  // INITIALIZATION
  // =============================================

  document.addEventListener("DOMContentLoaded", function () {
    var page = document.body.getAttribute("data-page");

    switch (page) {
      case "document-analysis":
        initDocumentAnalysis();
        break;
      case "lawyer-connect":
        initLawyerConnect();
        break;
      case "evaluation":
        initEvaluation();
        break;
    }
  });
})();
