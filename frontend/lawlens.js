// frontend/lawlens.js
// Unified JavaScript controller for LawBot 2.0
// Single source of truth for Document Analysis, Lawyer Connect, and Evaluation pages.

(function () {
  "use strict";

  var API_BASE = ""; // Same origin

  // =============================================
  // SHARED UTILITIES & ACCESSIBLE CONTROLS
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

  function openNativeDialog(dialogEl) {
    if (!dialogEl) return;
    if (typeof dialogEl.showModal === "function") {
      if (!dialogEl.open) dialogEl.showModal();
    } else {
      dialogEl.setAttribute("open", "");
    }
  }

  function closeNativeDialog(dialogEl) {
    if (!dialogEl) return;
    if (typeof dialogEl.close === "function") {
      if (dialogEl.open) dialogEl.close();
      dialogEl.returnValue = "";
    } else {
      dialogEl.removeAttribute("open");
    }
  }

  function installDialogLightDismissFallback() {
    if ("closedBy" in HTMLDialogElement.prototype) return;
    var isOutside = function (e, dialog) {
      var r = dialog.getBoundingClientRect();
      return (
        e.clientX < r.left ||
        e.clientX > r.right ||
        e.clientY < r.top ||
        e.clientY > r.bottom
      );
    };
    document.querySelectorAll('dialog[closedby="any"]').forEach(function (dialog) {
      var pressedOutside = false;
      dialog.addEventListener("pointerdown", function (e) {
        pressedOutside = isOutside(e, dialog);
      });
      dialog.addEventListener("pointerup", function (e) {
        if (pressedOutside && isOutside(e, dialog)) closeNativeDialog(dialog);
      });
    });
  }

  function initAccessibleValidation(root) {
    var scope = root || document;
    var announcer = document.getElementById("lawlens-aria-announcer");
    if (!announcer) {
      announcer = document.createElement("div");
      announcer.id = "lawlens-aria-announcer";
      announcer.setAttribute("aria-live", "polite");
      announcer.className = "visually-hidden";
      document.body.appendChild(announcer);
    }
    var announceTimer;
    var flagged = new WeakSet();

    var linkError = function (el, shown) {
      var errId = el.dataset && el.dataset.error;
      if (!errId) return;
      var ids = (el.getAttribute("aria-describedby") || "")
        .split(/\s+/)
        .filter(function (id) {
          return id && id !== errId;
        });
      if (shown) ids.push(errId);
      if (ids.length) el.setAttribute("aria-describedby", ids.join(" "));
      else el.removeAttribute("aria-describedby");
    };

    var syncAria = function (el, announce) {
      if (!el || !el.matches || !el.matches("input, select, textarea")) return;
      var supportsUserInvalid = CSS.supports("selector(:user-invalid)");
      var invalid = supportsUserInvalid
        ? el.matches(":user-invalid")
        : flagged.has(el) && !el.validity.valid;
      if (invalid) {
        el.classList.add("user-invalid-fallback");
        el.setAttribute("aria-invalid", "true");
        linkError(el, true);
        flagged.add(el);
        if (announce && el.dataset && el.dataset.error) {
          var errEl = document.getElementById(el.dataset.error);
          if (errEl) {
            clearTimeout(announceTimer);
            announceTimer = setTimeout(function () {
              announcer.textContent = errEl.textContent.trim();
            }, 350);
          }
        }
      } else {
        el.classList.remove("user-invalid-fallback");
        el.setAttribute("aria-invalid", "false");
        linkError(el, false);
      }
    };

    scope.querySelectorAll("input, select, textarea").forEach(function (el) {
      if (!el.hasAttribute("aria-invalid")) {
        el.setAttribute("aria-invalid", "false");
      }
    });

    scope.addEventListener(
      "blur",
      function (e) {
        if (e.target && e.target.checkValidity) {
          flagged.add(e.target);
          syncAria(e.target, true);
        }
      },
      true
    );
    scope.addEventListener("input", function (e) {
      if (e.target && e.target.hasAttribute("aria-invalid")) {
        syncAria(e.target, false);
      }
    });
    scope.addEventListener(
      "invalid",
      function (e) {
        flagged.add(e.target);
        syncAria(e.target, false);
      },
      true
    );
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
  // LAWYER CONNECT PAGE (AI INTAKE + VERIFIED DB + ADMIN)
  // =============================================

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
    var lawyerGridEl = document.getElementById("lawyerGrid");
    if (!lawyerGridEl) return;

    installDialogLightDismissFallback();
    initAccessibleValidation(document);

    // Intake elements
    var intakeThread = document.getElementById("intakeThread");
    var intakeForm = document.getElementById("intakeForm");
    var intakeMessageInput = document.getElementById("intakeMessageInput");
    var intakeStructuredBox = document.getElementById("intakeStructuredBox");
    var intakeMetaGrid = document.getElementById("intakeMetaGrid");
    var intakeUrgencyBadge = document.getElementById("intakeUrgencyBadge");
    var intakeFollowUpsBox = document.getElementById("intakeFollowUpsBox");
    var findMatchesBtn = document.getElementById("findMatchesBtn");
    var resetIntakeBtn = document.getElementById("resetIntakeBtn");

    var recommendationsSection = document.getElementById("recommendationsSection");
    var recommendationSubtitle = document.getElementById("recommendationSubtitle");
    var recommendationsGrid = document.getElementById("recommendationsGrid");

    // Directory filter elements
    var lawyerFilterForm = document.getElementById("lawyerFilterForm");
    var filterSearch = document.getElementById("filterSearch");
    var filterSpecialization = document.getElementById("filterSpecialization");
    var filterLocation = document.getElementById("filterLocation");
    var filterLanguage = document.getElementById("filterLanguage");
    var filterMode = document.getElementById("filterMode");
    var filterMinExp = document.getElementById("filterMinExp");
    var filterSort = document.getElementById("filterSort");
    var filterAvailableOnly = document.getElementById("filterAvailableOnly");
    var resetFiltersBtn = document.getElementById("resetFilters");
    var lawyerCountEl = document.getElementById("lawyerCount");
    var unverifiedNoticeText = document.getElementById("unverifiedNoticeText");
    var lawyerPagination = document.getElementById("lawyerPagination");
    var prevPageBtn = document.getElementById("prevPageBtn");
    var nextPageBtn = document.getElementById("nextPageBtn");
    var pageIndicator = document.getElementById("pageIndicator");

    // Modals (<dialog>)
    var lawyerModal = document.getElementById("lawyerModal");
    var closeLawyerModalBtn = document.getElementById("closeLawyerModalBtn");
    var dismissLawyerModalBtn = document.getElementById("dismissLawyerModalBtn");
    var requestConsultationFromProfileBtn = document.getElementById("requestConsultationFromProfileBtn");

    var consultationModal = document.getElementById("consultationModal");
    var closeConsultationModalBtn = document.getElementById("closeConsultationModalBtn");
    var cancelConsultationBtn = document.getElementById("cancelConsultationBtn");
    var consultationForm = document.getElementById("consultationForm");
    var consultationSuccessEl = document.getElementById("consultationSuccess");
    var consultationSuccessMessage = document.getElementById("consultationSuccessMessage");
    var consultationModalError = document.getElementById("consultationModalError");
    var consultationModalErrorText = document.getElementById("consultationModalErrorText");
    var prepareBriefBtn = document.getElementById("prepareBriefBtn");
    var preparedBriefBox = document.getElementById("preparedBriefBox");

    var adminModal = document.getElementById("adminModal");
    var openAdminPortalBtn = document.getElementById("openAdminPortalBtn");
    var closeAdminModalBtn = document.getElementById("closeAdminModalBtn");
    var adminTokenInput = document.getElementById("adminTokenInput");
    var adminUnlockBtn = document.getElementById("adminUnlockBtn");
    var adminPortalError = document.getElementById("adminPortalError");
    var adminPortalErrorText = document.getElementById("adminPortalErrorText");
    var adminWorkspace = document.getElementById("adminWorkspace");

    var activeLawyer = null;
    var currentPage = 1;
    var totalPages = 1;
    var intakeHistory = [];
    var currentIntakeContext = {};
    var adminToken = "";

    // --- AI Intake & Recommendations ---

    function appendIntakeMsg(role, text) {
      if (!intakeThread) return;
      var div = document.createElement("div");
      div.className = "doc-chat-msg " + role;
      div.innerHTML = formatParagraphs(text);
      intakeThread.appendChild(div);
      intakeThread.scrollTop = intakeThread.scrollHeight;
    }

    async function runRecommendations() {
      if (!recommendationsSection || !recommendationsGrid) return;
      recommendationsSection.style.display = "block";
      recommendationsGrid.innerHTML = '<div class="text-sm text-muted">Ranking verified advocates...</div>';

      try {
        var res = await fetch(API_BASE + "/lawyers/recommendations", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            legal_category: currentIntakeContext.legal_category || "",
            issue: currentIntakeContext.issue || "",
            specializations: currentIntakeContext.specializations || [],
            location: currentIntakeContext.location || null,
            consultation_mode: currentIntakeContext.consultation_mode || null,
            language: currentIntakeContext.language || null,
            urgency: currentIntakeContext.urgency || "Normal",
            top_k: 5,
          }),
        });
        if (!res.ok) throw new Error(await parseErrorResponse(res, "Recommendation error"));
        var data = await res.json();
        var recs = data.recommendations || [];

        if (!recs.length) {
          setText(recommendationSubtitle, data.no_match_reason || "No verified advocates matched.");
          recommendationsGrid.innerHTML =
            '<div class="card p-4" style="grid-column: 1 / -1;">' +
            '<strong class="text-primary">No Verified Match Available</strong>' +
            '<p class="text-sm text-muted mt-1 mb-0">' +
            escapeHtml(data.no_match_reason || "No verified lawyers matched your criteria.") +
            "</p></div>";
          return;
        }

        setText(
          recommendationSubtitle,
          "Top " + recs.length + " verified advocate(s) matched from " + data.total_verified_candidates + " verified record(s)."
        );
        recommendationsGrid.innerHTML = "";
        recs.forEach(function (rec) {
          var l = rec.lawyer;
          var ex = rec.explanation || {};
          var card = document.createElement("div");
          card.className = "lawyer-card";
          card.innerHTML =
            '<div class="flex items-center justify-between gap-2 mb-2">' +
            '<span class="match-score-pill">#' + rec.rank + " · Match " + rec.match_score + "%</span>" +
            '<span class="badge badge-success">Verified</span></div>' +
            '<h3 class="lawyer-card-name">' + escapeHtml(l.name) + "</h3>" +
            '<div class="text-xs text-muted mb-2">' +
            escapeHtml((l.practice_areas || []).join(", ") || l.specialization) +
            " · " +
            escapeHtml(l.location) +
            "</div>" +
            '<p class="text-sm mb-2">' + escapeHtml(ex.summary || "") + "</p>" +
            '<div class="text-xs text-muted mb-3"><strong>Verified Experience:</strong> ' +
            escapeHtml(ex.verified_experience || "Not verified") +
            (ex.limitations && ex.limitations.length
              ? "<br><strong>Limitations:</strong> " + escapeHtml(ex.limitations[0])
              : "") +
            "</div>" +
            '<div class="lawyer-card-footer">' +
            '<button type="button" class="btn btn-secondary btn-sm rec-view-btn">View Profile</button>' +
            '<button type="button" class="btn btn-primary btn-sm rec-consult-btn">Request Consultation</button>' +
            "</div>";

          card.querySelector(".rec-view-btn").addEventListener("click", function () {
            openLawyerProfile(l.id);
          });
          card.querySelector(".rec-consult-btn").addEventListener("click", function () {
            openConsultationModal(l);
          });
          recommendationsGrid.appendChild(card);
        });
      } catch (err) {
        recommendationsGrid.innerHTML =
          '<div class="alert alert-danger" style="grid-column:1/-1;">' + escapeHtml(err.message) + "</div>";
      }
    }

    async function submitIntakeMessage(msgText) {
      if (!msgText.trim()) return;
      var locVal = (document.getElementById("intakeLocationInput") || {}).value || "";
      var specVal = (document.getElementById("intakeSpecInput") || {}).value || "";
      var urgVal = (document.getElementById("intakeUrgencyInput") || {}).value || "";
      var detVal = (document.getElementById("intakeDetailsInput") || {}).value || "";

      var mergedCtx = Object.assign({}, currentIntakeContext);
      if (locVal.trim()) mergedCtx.location = locVal.trim();
      if (specVal.trim()) mergedCtx.preferred_specialization = specVal.trim();
      if (urgVal.trim()) mergedCtx.urgency = urgVal.trim();
      if (detVal.trim()) mergedCtx.additional_details = detVal.trim();

      appendIntakeMsg("user", msgText.trim());
      intakeHistory.push({ role: "user", content: msgText.trim() });
      if (intakeMessageInput) intakeMessageInput.value = "";

      try {
        var res = await fetch(API_BASE + "/lawyers/ai/intake", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            message: msgText.trim(),
            conversation_history: intakeHistory,
            existing_context: mergedCtx,
          }),
        });
        if (!res.ok) throw new Error(await parseErrorResponse(res, "Intake error"));
        var data = await res.json();
        currentIntakeContext = data;

        var reply =
          "Identified Category: " +
          data.legal_category +
          " — Suggested Specialization: " +
          (data.suggested_specialization || (data.specializations || [])[0] || data.legal_category) +
          ".";
        if (data.follow_up_questions && data.follow_up_questions.length) {
          reply += "\n\nFollow-up question(s):\n- " + data.follow_up_questions.join("\n- ");
        }
        appendIntakeMsg("assistant", reply);
        intakeHistory.push({ role: "assistant", content: reply });

        if (intakeStructuredBox && intakeMetaGrid && intakeUrgencyBadge) {
          intakeStructuredBox.style.display = "block";
          setText(intakeUrgencyBadge, (data.urgency || "Normal") + " Urgency");
          setText(document.getElementById("intakeProblemSummary"), data.problem_summary || "");
          intakeMetaGrid.innerHTML =
            '<div class="meta-item"><span class="meta-label">Category</span><span class="meta-value text-sm">' +
            escapeHtml(data.legal_category) +
            "</span></div>" +
            '<div class="meta-item"><span class="meta-label">Suggested Specialization</span><span class="meta-value text-sm">' +
            escapeHtml(data.suggested_specialization || (data.specializations || []).join(", ")) +
            "</span></div>" +
            '<div class="meta-item"><span class="meta-label">Location</span><span class="meta-value text-sm">' +
            escapeHtml(data.location || "Not specified") +
            "</span></div>" +
            '<div class="meta-item"><span class="meta-label">Mode / Language</span><span class="meta-value text-sm">' +
            escapeHtml((data.consultation_mode || "Any") + " / " + (data.language || "Any")) +
            "</span></div>";

          var kwBox = document.getElementById("intakeKeywordsBox");
          if (kwBox) {
            kwBox.innerHTML = (data.search_keywords || []).length
              ? "<strong>Relevant Search Keywords:</strong> " +
                escapeHtml((data.search_keywords || []).join(", "))
              : "";
          }
          var stepsBox = document.getElementById("intakeNextStepsBox");
          if (stepsBox) {
            var nextSteps = data.recommended_next_steps || [];
            stepsBox.innerHTML = nextSteps.length
              ? "<strong>Recommended Next Steps:</strong><ul class='mt-1 mb-0'>" +
                nextSteps
                  .map(function (st) {
                    return "<li>" + escapeHtml(st) + "</li>";
                  })
                  .join("") +
                "</ul>"
              : "";
          }
        }
        if (intakeFollowUpsBox) {
          if (data.follow_up_questions && data.follow_up_questions.length) {
            intakeFollowUpsBox.style.display = "block";
            intakeFollowUpsBox.innerHTML =
              '<div class="text-xs text-primary"><strong>Helpful details you can reply with:</strong> ' +
              escapeHtml(data.follow_up_questions.join(" | ")) +
              "</div>";
          } else {
            intakeFollowUpsBox.style.display = "none";
          }
        }
        runRecommendations();
      } catch (err) {
        appendIntakeMsg("assistant", "Intake error: " + err.message);
      }
    }

    if (intakeForm && intakeMessageInput) {
      intakeMessageInput.addEventListener("keydown", function (e) {
        if (e.isComposing) return;
      });
      intakeForm.addEventListener("submit", function (e) {
        e.preventDefault();
        submitIntakeMessage(intakeMessageInput.value);
      });
    }
    document.querySelectorAll("[data-intake-example]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        submitIntakeMessage(btn.getAttribute("data-intake-example") || "");
      });
    });
    if (findMatchesBtn) findMatchesBtn.addEventListener("click", runRecommendations);
    if (resetIntakeBtn) {
      resetIntakeBtn.addEventListener("click", function () {
        intakeHistory = [];
        currentIntakeContext = {};
        if (intakeStructuredBox) intakeStructuredBox.style.display = "none";
        if (recommendationsSection) recommendationsSection.style.display = "none";
        if (intakeThread) {
          intakeThread.innerHTML =
            '<div class="text-sm text-muted">Describe your legal situation below.</div>';
        }
      });
    }

    // --- Dynamic Verified Directory ---

    function renderLawyers(resp) {
      var lawyers = resp.lawyers || [];
      totalPages = resp.total_pages || 1;
      currentPage = resp.page || 1;

      if (unverifiedNoticeText) {
        unverifiedNoticeText.textContent = resp.pending_or_unverified_count
          ? resp.pending_or_unverified_count +
            " unverified record(s) excluded pending administrator verification."
          : "";
      }

      lawyerGridEl.innerHTML = "";
      if (!lawyers.length) {
        setText(lawyerCountEl, "Showing 0 verified advocates");
        lawyerGridEl.innerHTML =
          '<div class="card p-6 text-center" style="grid-column: 1 / -1;">' +
          '<h3 class="text-primary">No verified advocates match your current filters</h3>' +
          '<p class="text-sm text-muted mb-3">Only administrator-verified advocate profiles appear in public listings. Reset filters or open the Admin Verification & Import portal to verify or import advocates.</p>' +
          '<button type="button" class="btn btn-secondary btn-sm" id="emptyStateResetBtn">Reset Filters</button>' +
          "</div>";
        var resetBtn = document.getElementById("emptyStateResetBtn");
        if (resetBtn) resetBtn.addEventListener("click", resetAllFilters);
        if (lawyerPagination) lawyerPagination.style.display = "none";
        return;
      }

      setText(
        lawyerCountEl,
        "Showing " + lawyers.length + " of " + resp.total + " verified advocate(s)"
      );

      lawyers.forEach(function (lawyer) {
        var card = document.createElement("div");
        card.className = "lawyer-card";
        var areas = (lawyer.practice_areas || []).join(", ") || lawyer.specialization;
        var expLabel =
          lawyer.is_verified_experience && lawyer.experience_years
            ? lawyer.experience_years + " yrs (Verified)"
            : "Experience not verified";

        card.innerHTML =
          '<div class="lawyer-card-header">' +
          '<div class="initials-circle" aria-hidden="true">' +
          escapeHtml(getInitials(lawyer.name)) +
          "</div>" +
          '<div class="lawyer-card-title-group">' +
          '<h3 class="lawyer-card-name">' +
          escapeHtml(lawyer.name) +
          "</h3>" +
          '<span class="badge badge-success">Verified</span> ' +
          '<span class="badge badge-accent">' +
          escapeHtml(areas) +
          "</span></div></div>" +
          '<div class="lawyer-meta-list">' +
          "<div><strong>Location:</strong> " +
          escapeHtml(lawyer.location) +
          "</div>" +
          (lawyer.law_firm
            ? "<div><strong>Firm:</strong> " + escapeHtml(lawyer.law_firm) + "</div>"
            : "") +
          "<div><strong>Experience:</strong> " +
          escapeHtml(expLabel) +
          "</div>" +
          "<div><strong>Languages:</strong> " +
          escapeHtml((lawyer.languages || []).join(", ") || "Not specified") +
          "</div>" +
          "<div><strong>Modes:</strong> " +
          escapeHtml((lawyer.consultation_modes || []).join(", ") || "Not specified") +
          "</div></div>" +
          '<div class="lawyer-card-footer">' +
          '<button type="button" class="btn btn-secondary btn-sm view-profile-btn">View Profile</button>' +
          '<button type="button" class="btn btn-primary btn-sm book-consult-btn">Request Consultation</button>' +
          "</div>";

        card.querySelector(".view-profile-btn").addEventListener("click", function () {
          openLawyerProfile(lawyer.id);
        });
        card.querySelector(".book-consult-btn").addEventListener("click", function () {
          openConsultationModal(lawyer);
        });
        lawyerGridEl.appendChild(card);
      });

      if (lawyerPagination) {
        lawyerPagination.style.display = totalPages > 1 ? "flex" : "none";
        setText(pageIndicator, "Page " + currentPage + " of " + totalPages);
        if (prevPageBtn) prevPageBtn.disabled = currentPage <= 1;
        if (nextPageBtn) nextPageBtn.disabled = currentPage >= totalPages;
      }
    }

    async function loadFilterOptions() {
      try {
        var res = await fetch(API_BASE + "/lawyers/filters?verified_only=true");
        if (!res.ok) return;
        var opts = await res.json();
        populateSelectOptions(filterSpecialization, opts.specializations || [], "All Practice Areas");
        populateSelectOptions(filterLocation, opts.locations || [], "All Locations");
        populateSelectOptions(filterLanguage, opts.languages || [], "All Languages");
      } catch (e) {}
    }

    async function loadLawyers(pageNum) {
      currentPage = pageNum || 1;
      setText(lawyerCountEl, "Loading verified advocates...");
      var params = new URLSearchParams();
      params.set("verified_only", "true");
      params.set("page", String(currentPage));
      params.set("page_size", "9");
      if (filterSearch && filterSearch.value.trim()) params.set("search", filterSearch.value.trim());
      if (filterSpecialization && filterSpecialization.value) params.set("specialization", filterSpecialization.value);
      if (filterLocation && filterLocation.value) params.set("location", filterLocation.value);
      if (filterLanguage && filterLanguage.value) params.set("language", filterLanguage.value);
      if (filterMode && filterMode.value) params.set("consultation_mode", filterMode.value);
      if (filterMinExp && filterMinExp.value) params.set("min_experience", filterMinExp.value);
      if (filterSort && filterSort.value) params.set("sort_by", filterSort.value);
      if (filterAvailableOnly && filterAvailableOnly.checked) params.set("available_only", "true");

      try {
        var res = await fetch(API_BASE + "/lawyers?" + params.toString());
        if (!res.ok) throw new Error(await parseErrorResponse(res, "Failed to load lawyers."));
        renderLawyers(await res.json());
      } catch (err) {
        lawyerGridEl.innerHTML =
          '<div class="alert alert-danger" style="grid-column:1/-1;">' + escapeHtml(err.message) + "</div>";
      }
    }

    function resetAllFilters() {
      if (lawyerFilterForm) lawyerFilterForm.reset();
      loadLawyers(1);
    }

    async function openLawyerProfile(lawyerId) {
      try {
        var res = await fetch(API_BASE + "/lawyers/" + encodeURIComponent(lawyerId));
        if (!res.ok) throw new Error(await parseErrorResponse(res, "Could not load profile."));
        var lawyer = await res.json();
        activeLawyer = lawyer;

        setText(document.getElementById("modalLawyerAvatar"), getInitials(lawyer.name));
        setText(document.getElementById("modalLawyerName"), lawyer.name);
        setText(document.getElementById("modalLawyerDesignation"), lawyer.designation || "Advocate");
        var vBadge = document.getElementById("modalLawyerVerificationBadge");
        if (vBadge) {
          vBadge.textContent = lawyer.verification_status;
          vBadge.className = "badge " + (lawyer.is_verified ? "badge-success" : "badge-warning");
        }

        var photoWrap = document.getElementById("modalLawyerPhotoWrap");
        var photoEl = document.getElementById("modalLawyerPhoto");
        if (photoWrap && photoEl) {
          if (lawyer.photo_url) {
            photoEl.src = lawyer.photo_url;
            photoWrap.style.display = "block";
          } else {
            photoWrap.style.display = "none";
          }
        }

        setText(document.getElementById("modalLawyerSpecialization"), (lawyer.practice_areas || []).join(", ") || "Not specified");
        setText(document.getElementById("modalLawyerLocation"), lawyer.location || "Not specified");
        setText(document.getElementById("modalLawyerFirm"), lawyer.law_firm || "Independent Practice / Not specified");
        setText(
          document.getElementById("modalLawyerExperience"),
          lawyer.is_verified_experience && lawyer.experience_years
            ? lawyer.experience_years + " Years (Verified)"
            : "Not independently verified"
        );
        setText(document.getElementById("modalLawyerQualifications"), lawyer.qualifications || "Not verified / Not listed");
        setText(document.getElementById("modalLawyerLanguages"), (lawyer.languages || []).join(", ") || "Not specified");
        setText(document.getElementById("modalLawyerModes"), (lawyer.consultation_modes || []).join(", ") || "Not specified");
        setText(document.getElementById("modalLawyerFee"), lawyer.consultation_fee || "Not listed");
        setText(document.getElementById("modalLawyerProfile"), lawyer.profile || "No biography published.");
        setText(document.getElementById("modalLawyerContact"), lawyer.public_contact || "Shared upon inquiry review");

        var availEl = document.getElementById("modalLawyerAvailability");
        if (availEl) {
          var slots = lawyer.availability_slots || [];
          availEl.innerHTML = slots.length
            ? "<ul>" +
              slots
                .map(function (s) {
                  return (
                    "<li>" +
                    escapeHtml(s.day_of_week + ": " + s.start_time + "–" + s.end_time + " " + s.timezone + " (" + s.consultation_mode + ")") +
                    "</li>"
                  );
                })
                .join("") +
              "</ul>"
            : "Real-time availability slots are not maintained for this advocate. Submit a consultation request to coordinate scheduling.";
        }

        var provEl = document.getElementById("modalLawyerProvenance");
        if (provEl) {
          provEl.innerHTML =
            "Source: " +
            escapeHtml(lawyer.data_source || "Unknown") +
            (lawyer.profile_url
              ? ' · <a href="' + escapeHtml(lawyer.profile_url) + '" target="_blank" rel="noopener noreferrer">Official Profile URL</a>'
              : "");
        }

        openNativeDialog(lawyerModal);
      } catch (err) {
        alert(err.message);
      }
    }

    function openConsultationModal(lawyer) {
      closeNativeDialog(lawyerModal);
      activeLawyer = lawyer;
      var idInput = document.getElementById("consultationLawyerId");
      if (idInput) idInput.value = lawyer ? String(lawyer.id) : "";

      var subEl = document.getElementById("consultationModalSubtitle");
      setText(
        subEl,
        lawyer
          ? "Request with " + lawyer.name + " (" + ((lawyer.practice_areas || []).join(", ") || lawyer.specialization) + ")"
          : "Consultation request"
      );

      if (currentIntakeContext && currentIntakeContext.issue) {
        var issueEl = document.getElementById("consultationLegalIssue");
        if (issueEl && !issueEl.value) issueEl.value = currentIntakeContext.issue;
      }
      if (consultationModalError) consultationModalError.style.display = "none";
      openNativeDialog(consultationModal);
    }

    if (lawyerFilterForm) {
      lawyerFilterForm.addEventListener("submit", function (e) {
        e.preventDefault();
        loadLawyers(1);
      });
    }
    if (resetFiltersBtn) resetFiltersBtn.addEventListener("click", resetAllFilters);
    if (prevPageBtn) prevPageBtn.addEventListener("click", function () { if (currentPage > 1) loadLawyers(currentPage - 1); });
    if (nextPageBtn) nextPageBtn.addEventListener("click", function () { if (currentPage < totalPages) loadLawyers(currentPage + 1); });

    if (closeLawyerModalBtn) closeLawyerModalBtn.addEventListener("click", function () { closeNativeDialog(lawyerModal); });
    if (dismissLawyerModalBtn) dismissLawyerModalBtn.addEventListener("click", function () { closeNativeDialog(lawyerModal); });
    if (requestConsultationFromProfileBtn) {
      requestConsultationFromProfileBtn.addEventListener("click", function () {
        openConsultationModal(activeLawyer);
      });
    }
    if (closeConsultationModalBtn) closeConsultationModalBtn.addEventListener("click", function () { closeNativeDialog(consultationModal); });
    if (cancelConsultationBtn) cancelConsultationBtn.addEventListener("click", function () { closeNativeDialog(consultationModal); });

    if (prepareBriefBtn) {
      prepareBriefBtn.addEventListener("click", async function () {
        var issue = (document.getElementById("consultationLegalIssue") || {}).value || "";
        var desc = (document.getElementById("consultationDescription") || {}).value || "";
        var date = (document.getElementById("consultationDate") || {}).value || "";
        try {
          var res = await fetch(API_BASE + "/lawyers/ai/prepare-consultation", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
              legal_issue: issue,
              facts: desc,
              important_dates: date,
              intake_context: currentIntakeContext,
            }),
          });
          if (!res.ok) throw new Error(await parseErrorResponse(res, "Could not prepare summary."));
          var brief = await res.json();
          if (preparedBriefBox) preparedBriefBox.style.display = "block";
          document.getElementById("briefConcernInput").value = brief.legal_concern || "";
          document.getElementById("briefFactsInput").value = brief.facts_provided || "";
          document.getElementById("briefQuestionsInput").value = (brief.main_questions || []).join("\n");
          document.getElementById("briefDocsInput").value = (brief.documents_to_bring || []).join("\n");
        } catch (err) {
          if (consultationModalError) consultationModalError.style.display = "flex";
          setText(consultationModalErrorText, err.message);
        }
      });
    }

    if (consultationForm) {
      consultationForm.addEventListener("submit", async function (e) {
        e.preventDefault();
        if (consultationModalError) consultationModalError.style.display = "none";

        var consentEl = document.getElementById("consultationConsent");
        if (!consentEl || !consentEl.checked) {
          if (consultationModalError) consultationModalError.style.display = "flex";
          setText(consultationModalErrorText, "Explicit consent is required before submitting your consultation request.");
          return;
        }

        var payload = {
          name: document.getElementById("consultationName").value.trim(),
          contact_info: document.getElementById("consultationContact").value.trim(),
          legal_issue: document.getElementById("consultationLegalIssue").value.trim(),
          consultation_mode: document.getElementById("consultationMode").value,
          preferred_language: document.getElementById("consultationLanguage").value,
          preferred_date: document.getElementById("consultationDate").value,
          description: document.getElementById("consultationDescription").value.trim(),
          lawyer_id: activeLawyer ? Number(activeLawyer.id) : null,
          urgency: (currentIntakeContext && currentIntakeContext.urgency) || "Normal",
          consent_given: true,
          case_summary:
            preparedBriefBox && preparedBriefBox.style.display !== "none"
              ? {
                  legal_concern: document.getElementById("briefConcernInput").value.trim(),
                  facts_provided: document.getElementById("briefFactsInput").value.trim(),
                  main_questions: document.getElementById("briefQuestionsInput").value.split("\n").filter(Boolean),
                  documents_to_bring: document.getElementById("briefDocsInput").value.split("\n").filter(Boolean),
                }
              : null,
        };

        try {
          var res = await fetch(API_BASE + "/consultations", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          if (!res.ok) {
            throw new Error(await parseErrorResponse(res, "Consultation submission failed."));
          }
          var result = await res.json();
          closeNativeDialog(consultationModal);
          consultationForm.reset();
          if (preparedBriefBox) preparedBriefBox.style.display = "none";
          if (consultationSuccessEl && consultationSuccessMessage) {
            setText(
              consultationSuccessMessage,
              "Request #" + result.id + ": " + result.message
            );
            consultationSuccessEl.removeAttribute("hidden");
            consultationSuccessEl.style.display = "flex";
          }
          var trId = document.getElementById("trackRequestId");
          var trContact = document.getElementById("trackContactInfo");
          if (trId && result.id) trId.value = String(result.id);
          if (trContact && payload.contact_info) trContact.value = payload.contact_info;
        } catch (err) {
          if (consultationModalError) consultationModalError.style.display = "flex";
          setText(consultationModalErrorText, err.message);
        }
      });
    }

    var trackStatusForm = document.getElementById("trackStatusForm");
    if (trackStatusForm) {
      trackStatusForm.addEventListener("submit", async function (e) {
        e.preventDefault();
        var reqId = (document.getElementById("trackRequestId") || {}).value || "";
        var contact = (document.getElementById("trackContactInfo") || {}).value || "";
        var outEl = document.getElementById("trackStatusResult");
        if (!outEl) return;
        outEl.style.display = "block";
        outEl.innerHTML = '<span class="text-xs text-muted">Checking status...</span>';
        try {
          var url =
            API_BASE +
            "/consultations/status?request_id=" +
            encodeURIComponent(reqId) +
            "&contact=" +
            encodeURIComponent(contact.trim());
          var res = await fetch(url);
          if (!res.ok) {
            throw new Error(await parseErrorResponse(res, "Request not found."));
          }
          var st = await res.json();
          var badge =
            st.status === "Accepted"
              ? "badge-success"
              : st.status === "Rejected" || st.status === "Cancelled"
              ? "badge-danger"
              : "badge-info";
          outEl.innerHTML =
            '<div class="card p-3">' +
            '<div class="flex items-center justify-between gap-2 mb-1">' +
            "<strong>Request #" +
            escapeHtml(String(st.id)) +
            " · " +
            escapeHtml(st.legal_issue) +
            '</strong><span class="badge ' +
            badge +
            '">' +
            escapeHtml(st.status) +
            "</span></div>" +
            '<div class="text-xs text-muted">Advocate: ' +
            escapeHtml(st.lawyer_name || "General") +
            (st.admin_notes ? " · Notes: " + escapeHtml(st.admin_notes) : "") +
            "</div></div>";
        } catch (err) {
          outEl.innerHTML =
            '<div class="alert alert-danger"><div class="alert-content text-xs">' +
            escapeHtml(err.message) +
            "</div></div>";
        }
      });
    }

    // --- Admin Portal (<dialog>) ---

    function adminHeaders() {
      return {
        "Content-Type": "application/json",
        "X-Admin-Token": adminToken,
      };
    }

    async function loadAdminData() {
      if (adminPortalError) adminPortalError.style.display = "none";
      var filterStatusEl = document.getElementById("admFilterStatus");
      var filterParam =
        filterStatusEl && filterStatusEl.value
          ? "?verification_status=" + encodeURIComponent(filterStatusEl.value)
          : "";
      try {
        var resLawyers = await fetch(API_BASE + "/admin/lawyers" + filterParam, { headers: adminHeaders() });
        if (!resLawyers.ok) {
          throw new Error(await parseErrorResponse(resLawyers, "Admin authentication failed."));
        }
        var lawyersData = await resLawyers.json();
        var resConsults = await fetch(API_BASE + "/admin/consultations", { headers: adminHeaders() });
        var consultsData = resConsults.ok ? await resConsults.json() : { requests: [] };

        if (adminWorkspace) adminWorkspace.style.display = "block";
        renderAdminLawyers(lawyersData.lawyers || []);
        renderAdminConsultations(consultsData.requests || []);
      } catch (err) {
        if (adminWorkspace) adminWorkspace.style.display = "none";
        if (adminPortalError) adminPortalError.style.display = "flex";
        setText(adminPortalErrorText, err.message);
      }
    }

    function renderAdminLawyers(list) {
      var container = document.getElementById("adminLawyersList");
      if (!container) return;
      container.innerHTML = "";
      list.forEach(function (l) {
        var row = document.createElement("div");
        row.className = "card p-3";
        var conflictCount = Array.isArray(l.conflict_flags) ? l.conflict_flags.length : 0;
        row.innerHTML =
          '<div class="flex items-center justify-between flex-wrap gap-2">' +
          "<div><strong>" +
          escapeHtml(l.name) +
          '</strong> <span class="badge ' +
          (l.is_verified ? "badge-success" : "badge-warning") +
          '">' +
          escapeHtml(l.verification_status) +
          '</span><div class="text-xs text-muted">' +
          escapeHtml((l.practice_areas || []).join(", ")) +
          " · " +
          escapeHtml(l.location) +
          " · Source: " +
          escapeHtml(l.data_source) +
          (l.profile_url
            ? ' · <a href="' + escapeHtml(l.profile_url) + '" target="_blank" rel="noopener noreferrer">Inspect Source URL</a>'
            : " · No Source URL") +
          (conflictCount
            ? ' · <span class="text-danger">Conflicts (' + conflictCount + "): " + escapeHtml(l.conflict_flags.join("; ")) + "</span>"
            : "") +
          "</div></div>" +
          '<div class="flex gap-2">' +
          '<button type="button" class="btn btn-primary btn-sm adm-verify-btn">Verify</button>' +
          '<button type="button" class="btn btn-secondary btn-sm adm-reject-btn">Reject</button>' +
          "</div></div>";

        row.querySelector(".adm-verify-btn").addEventListener("click", async function () {
          await fetch(API_BASE + "/admin/lawyers/" + l.id + "/verification", {
            method: "PATCH",
            headers: adminHeaders(),
            body: JSON.stringify({ verification_status: "Verified", reason: "Verified by administrator", verify_experience: true }),
          });
          await loadAdminData();
          await loadFilterOptions();
          await loadLawyers(1);
        });
        row.querySelector(".adm-reject-btn").addEventListener("click", async function () {
          await fetch(API_BASE + "/admin/lawyers/" + l.id + "/verification", {
            method: "PATCH",
            headers: adminHeaders(),
            body: JSON.stringify({ verification_status: "Rejected", reason: "Rejected by administrator" }),
          });
          await loadAdminData();
          await loadFilterOptions();
          await loadLawyers(1);
        });
        container.appendChild(row);
      });
    }

    function renderAdminConsultations(reqs) {
      var container = document.getElementById("adminConsultationsList");
      if (!container) return;
      if (!reqs.length) {
        container.innerHTML = '<div class="text-sm text-muted">No consultation requests yet.</div>';
        return;
      }
      container.innerHTML = "";
      reqs.forEach(function (r) {
        var row = document.createElement("div");
        row.className = "card p-3";
        row.innerHTML =
          '<div class="flex items-center justify-between flex-wrap gap-2">' +
          "<div><strong>#" + r.id + " · " + escapeHtml(r.name) + "</strong> → " +
          escapeHtml(r.lawyer_name || "General") +
          ' <span class="badge badge-info">' + escapeHtml(r.status) + "</span>" +
          '<div class="text-xs text-muted">' + escapeHtml(r.legal_issue) + " · Contact: " + escapeHtml(r.contact_info) + "</div></div>" +
          '<div class="flex gap-2">' +
          '<button type="button" class="btn btn-primary btn-sm adm-accept-btn">Accept</button>' +
          '<button type="button" class="btn btn-secondary btn-sm adm-decline-btn">Reject</button>' +
          "</div></div>";
        row.querySelector(".adm-accept-btn").addEventListener("click", async function () {
          await fetch(API_BASE + "/admin/consultations/" + r.id, {
            method: "PATCH",
            headers: adminHeaders(),
            body: JSON.stringify({ status: "Accepted", admin_notes: "Accepted via admin portal" }),
          });
          loadAdminData();
        });
        row.querySelector(".adm-decline-btn").addEventListener("click", async function () {
          await fetch(API_BASE + "/admin/consultations/" + r.id, {
            method: "PATCH",
            headers: adminHeaders(),
            body: JSON.stringify({ status: "Rejected", admin_notes: "Declined via admin portal" }),
          });
          loadAdminData();
        });
        container.appendChild(row);
      });
    }

    if (openAdminPortalBtn) {
      openAdminPortalBtn.addEventListener("click", function () {
        openNativeDialog(adminModal);
      });
    }
    if (closeAdminModalBtn) {
      closeAdminModalBtn.addEventListener("click", function () {
        closeNativeDialog(adminModal);
      });
    }
    if (adminUnlockBtn) {
      adminUnlockBtn.addEventListener("click", function () {
        adminToken = (adminTokenInput && adminTokenInput.value.trim()) || "";
        loadAdminData();
      });
    }
    document.querySelectorAll("[data-admin-tab]").forEach(function (btn) {
      btn.addEventListener("click", function () {
        var targetId = btn.getAttribute("data-admin-tab");
        document.querySelectorAll("[data-admin-tab]").forEach(function (b) { b.classList.remove("active"); });
        btn.classList.add("active");
        document.querySelectorAll(".admin-tab-panel").forEach(function (p) {
          p.hidden = p.id !== targetId;
        });
      });
    });

    var adminCreateLawyerForm = document.getElementById("adminCreateLawyerForm");
    if (adminCreateLawyerForm) {
      adminCreateLawyerForm.addEventListener("submit", async function (e) {
        e.preventDefault();
        var res = await fetch(API_BASE + "/admin/lawyers", {
          method: "POST",
          headers: adminHeaders(),
          body: JSON.stringify({
            name: document.getElementById("admName").value.trim(),
            practice_areas: document.getElementById("admAreas").value.trim(),
            city: document.getElementById("admCity").value.trim(),
            state: document.getElementById("admState").value.trim(),
            law_firm: document.getElementById("admFirm").value.trim(),
            experience_years: Number(document.getElementById("admExp").value || 0),
            is_verified_experience: Number(document.getElementById("admExp").value || 0) > 0,
            profile_url: document.getElementById("admSourceUrl").value.trim(),
            verification_status: document.getElementById("admStatus").value,
          }),
        });
        if (res.ok) {
          adminCreateLawyerForm.reset();
          await loadAdminData();
          await loadFilterOptions();
          await loadLawyers(1);
        }
      });
    }

    var admFilterStatus = document.getElementById("admFilterStatus");
    if (admFilterStatus) {
      admFilterStatus.addEventListener("change", function () {
        if (adminToken) loadAdminData();
      });
    }

    var adminCsvImportForm = document.getElementById("adminCsvImportForm");
    if (adminCsvImportForm) {
      adminCsvImportForm.addEventListener("submit", async function (e) {
        e.preventDefault();
        var csvOut = document.getElementById("admCsvResult");
        if (csvOut) csvOut.style.display = "block";
        setText(csvOut, "Importing CSV...");
        try {
          var res = await fetch(API_BASE + "/lawyers/import", {
            method: "POST",
            headers: adminHeaders(),
            body: JSON.stringify({
              import_type: "csv",
              csv_text: document.getElementById("admCsvText").value,
            }),
          });
          if (!res.ok) {
            throw new Error(await parseErrorResponse(res, "CSV import failed."));
          }
          var summary = await res.json();
          var errNote =
            summary.errors && summary.errors.length
              ? " | Row errors: " +
                summary.errors
                  .map(function (er) {
                    return "Row " + er.row + ": " + er.error;
                  })
                  .join("; ")
              : "";
          if (csvOut) {
            csvOut.className = "text-xs mt-2 text-success";
            csvOut.textContent =
              "Imported: " +
              summary.inserted +
              ", Updated: " +
              summary.updated +
              ", Conflicts: " +
              summary.flagged_conflicts +
              ", Rejected rows: " +
              (summary.rejected_rows || 0) +
              errNote;
          }
          adminCsvImportForm.reset();
          loadAdminData();
        } catch (err) {
          if (csvOut) {
            csvOut.className = "text-xs mt-2 text-danger";
            csvOut.textContent = "Import error: " + err.message;
          }
        }
      });
    }

    var adminInspectSourceForm = document.getElementById("adminInspectSourceForm");
    if (adminInspectSourceForm) {
      adminInspectSourceForm.addEventListener("submit", async function (e) {
        e.preventDefault();
        var res = await fetch(API_BASE + "/admin/sources/inspect", {
          method: "POST",
          headers: adminHeaders(),
          body: JSON.stringify({
            source_type: document.getElementById("admInspectType").value,
            url: document.getElementById("admInspectUrl").value.trim(),
          }),
        });
        var data = await res.json();
        setText(document.getElementById("admInspectResult"), JSON.stringify(data, null, 2));
      });
    }

    loadFilterOptions();
    loadLawyers(1);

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
