import os
os.environ['OPENCV_LOG_LEVEL'] = 'OFF'

import base64
import cv2
import gradio as gr
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.detection import RoadDamageDetector
from src.detection.video_processor import DefectTracker, VideoProcessor
from src.evaluation.repair_suggestion import generate_repair_report
from src.preprocessing.IAT_enhance import get_iat_enhancer
from src.preprocessing.mode_choose import analyze_image_quality
from src.visualization import generate_statistics, visualize_detection

detector = None
enhancer = None
video_processor = None
tracker = None
ROOT = Path(__file__).parent.parent.parent
best_model_path = ROOT / "models" / "trained" / "best.pt"

CLASS_NAME_MAP = {
    'crack': '裂缝',
    'pothole': '坑洞',
}

SEVERITY_NAME_MAP = {
    'severe': '严重',
    'medium': '中等',
    'light': '轻微',
}

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff', '.webp'}
MODEL_STATUS = "可用" if best_model_path.exists() else "未找到"
ORBIT_IMAGE_PATHS = [
    Path("assets/samples/orbit/test_0000.jpg"),
    Path("assets/samples/orbit/test_0001.jpg"),
    Path("assets/samples/orbit/test_0002.jpg"),
    Path("assets/samples/orbit/test_0003.jpg"),
    Path("assets/samples/orbit/test_0004.jpg"),
]
ORBIT_IMAGE_CACHE = None
GALLERY_IMAGE_DIR = ROOT / "assets" / "samples" / "gallery"
GALLERY_IMAGE_CACHE = None
GLM_API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
GLM_MODEL = os.environ.get("GLM_MODEL", "glm-4.7-flash")
GLM_ADVICE_CACHE = {}
EMPTY_STATE = """
<div class="empty-state">
  <strong>等待输入</strong>
  <p>上传道路影像后显示检测结果、风险摘要和处置建议。</p>
</div>
"""

APP_JS = """
(function () {
  const init = () => {
    if (window.__roadDefectEffectsMounted || !document.body) return;
    window.__roadDefectEffectsMounted = true;

    const root = document.documentElement;
    const reducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
    const coarsePointer = window.matchMedia("(pointer: coarse)").matches;
    const narrowScreen = window.innerWidth < 700;

    const make = (className) => {
      const node = document.createElement("div");
      node.className = className;
      document.body.appendChild(node);
      return node;
    };

    const progress = make("scroll-progress");
    const cards = ".control-card,.result-card,.ai-card,.feature-tile,.swap-card,.hero-proof,.scanner-scene,.top-nav,.page-hero,.metric,.advice-item,.dataset-gallery,.gallery-card,.about-card,.bug-card";
    const interactive = `${cards}, .nav-links a, .nav-links button, .cta-row a, button`;
    const makeBurst = (clientX, clientY, className = "background-burst") => {
      if (reducedMotion) return;
      const burst = document.createElement("span");
      burst.className = className;
      burst.style.left = `${clientX}px`;
      burst.style.top = `${clientY}px`;
      document.body.appendChild(burst);
      window.setTimeout(() => burst.remove(), 860);
    };

    let glow = null;
    let dot = null;
    let trails = [];
    let x = window.innerWidth / 2;
    let y = window.innerHeight / 2;
    let trailX = x;
    let trailY = y;
    let effectsQuietUntil = 0;

    const quietEffects = (duration = 1800) => {
      effectsQuietUntil = Math.max(effectsQuietUntil, performance.now() + duration);
      document.body.classList.add("effects-quiet");
      window.setTimeout(() => {
        if (performance.now() >= effectsQuietUntil) document.body.classList.remove("effects-quiet");
      }, duration + 80);
    };

    const effectsAreQuiet = () =>
      performance.now() < effectsQuietUntil ||
      !!document.querySelector(".generating, [aria-busy='true'], .uploading");

    const moveTo = (node, px, py) => {
      if (node) node.style.transform = `translate3d(${px}px, ${py}px, 0)`;
    };

    if (!reducedMotion) {
      const canvas = document.createElement("canvas");
      canvas.className = "ambient-canvas dot-field-canvas";
      document.body.appendChild(canvas);
      const ctx = canvas.getContext("2d");
      if (!ctx) return;
      const dpr = Math.min(window.devicePixelRatio || 1, narrowScreen ? 1 : 1.2);
      const dots = [];
      const mouse = { x: -9999, y: -9999, prevX: -9999, prevY: -9999, speed: 0 };
      let dotPulse = 0;
      let engagement = 0;

      const buildDots = () => {
        dots.length = 0;
        const width = window.innerWidth;
        const height = window.innerHeight;
        const step = narrowScreen ? 24 : 18;
        const cols = Math.ceil(width / step) + 2;
        const rows = Math.ceil(height / step) + 2;
        const offsetX = (width - cols * step) / 2;
        const offsetY = (height - rows * step) / 2;
        for (let row = 0; row < rows; row++) {
          for (let col = 0; col < cols; col++) {
            const ax = offsetX + col * step;
            const ay = offsetY + row * step;
            dots.push({ ax, ay, sx: ax, sy: ay });
          }
        }
      };

      const resizeCanvas = () => {
        canvas.width = Math.floor(window.innerWidth * dpr);
        canvas.height = Math.floor(window.innerHeight * dpr);
        canvas.style.width = `${window.innerWidth}px`;
        canvas.style.height = `${window.innerHeight}px`;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        buildDots();
      };
      resizeCanvas();
      window.addEventListener("resize", resizeCanvas, { passive: true });
      window.addEventListener("pointermove", (event) => {
        mouse.x = event.clientX;
        mouse.y = event.clientY;
      }, { passive: true });
      window.addEventListener("pointerdown", () => {
        dotPulse = 1;
      }, { passive: true });

      const updateMouseSpeed = () => {
        const dx = mouse.prevX - mouse.x;
        const dy = mouse.prevY - mouse.y;
        const distance = Math.sqrt(dx * dx + dy * dy);
        mouse.speed += (distance - mouse.speed) * 0.48;
        if (mouse.speed < 0.001) mouse.speed = 0;
        mouse.prevX = mouse.x;
        mouse.prevY = mouse.y;
      };
      window.setInterval(updateMouseSpeed, 24);

      const drawAmbient = (time) => {
        const width = window.innerWidth;
        const height = window.innerHeight;
        const quiet = effectsAreQuiet();
        const targetEngagement = quiet ? 0 : Math.min(mouse.speed / 5, 1);
        engagement += (Math.max(targetEngagement, quiet ? 0 : dotPulse) - engagement) * 0.07;
        dotPulse *= 0.925;

        ctx.clearRect(0, 0, width, height);

        const fieldGlow = ctx.createRadialGradient(mouse.x, mouse.y, 0, mouse.x, mouse.y, 220);
        fieldGlow.addColorStop(0, `rgba(94, 211, 238, ${0.12 * engagement})`);
        fieldGlow.addColorStop(0.42, `rgba(94, 211, 238, ${0.045 * engagement})`);
        fieldGlow.addColorStop(1, "rgba(94, 211, 238, 0)");
        ctx.fillStyle = fieldGlow;
        ctx.fillRect(0, 0, width, height);

        ctx.globalCompositeOperation = "lighter";
        const gradient = ctx.createLinearGradient(0, 0, width, height);
        gradient.addColorStop(0, "rgba(94, 211, 238, 0.20)");
        gradient.addColorStop(1, "rgba(132, 171, 255, 0.12)");
        ctx.fillStyle = gradient;

        const cursorRadius = narrowScreen ? 260 : 430;
        const cursorRadiusSq = cursorRadius * cursorRadius;
        const pulseRadius = narrowScreen ? 360 : 620;
        const pulseRadiusSq = pulseRadius * pulseRadius;
        const t = time * 0.0012;
        ctx.beginPath();
        dots.forEach((dotPoint, index) => {
          if (quiet && index % 3 !== 0) return;
          const dx = mouse.x - dotPoint.ax;
          const dy = mouse.y - dotPoint.ay;
          const distSq = dx * dx + dy * dy;
          let targetX = dotPoint.ax;
          let targetY = dotPoint.ay + Math.sin(dotPoint.ax * 0.016 + t + index * 0.001) * 1.6;
          if (distSq < cursorRadiusSq && engagement > 0.01) {
            const distance = Math.max(Math.sqrt(distSq), 1);
            const influence = 1 - distance / cursorRadius;
            const push = influence * influence * 56 * engagement;
            targetX -= (dx / distance) * push;
            targetY -= (dy / distance) * push;
          }
          if (dotPulse > 0.01 && distSq < pulseRadiusSq) {
            const distance = Math.max(Math.sqrt(distSq), 1);
            const influence = 1 - distance / pulseRadius;
            targetX -= (dx / distance) * influence * 34 * dotPulse;
            targetY -= (dy / distance) * influence * 34 * dotPulse;
          }
          dotPoint.sx += (targetX - dotPoint.sx) * 0.16;
          dotPoint.sy += (targetY - dotPoint.sy) * 0.16;
          const radius = 0.9 + Math.min(engagement, 0.8) * 0.7;
          ctx.moveTo(dotPoint.sx + radius, dotPoint.sy);
          ctx.arc(dotPoint.sx, dotPoint.sy, radius, 0, Math.PI * 2);
        });
        ctx.fill();
        ctx.globalCompositeOperation = "source-over";

        if (engagement > 0.02) {
          const ray = ctx.createRadialGradient(mouse.x, mouse.y, 0, mouse.x, mouse.y, 130);
          ray.addColorStop(0, `rgba(94, 211, 238, ${0.18 * engagement})`);
          ray.addColorStop(1, "rgba(94, 211, 238, 0)");
          ctx.fillStyle = ray;
          ctx.beginPath();
          ctx.arc(mouse.x, mouse.y, 130, 0, Math.PI * 2);
          ctx.fill();
        }

        requestAnimationFrame(drawAmbient);
      };
      requestAnimationFrame(drawAmbient);

      if (!coarsePointer && !narrowScreen) {
        glow = make("cursor-glow");
        dot = make("cursor-dot");
        trails = Array.from({ length: 9 }, (_, i) => {
          const node = make("cursor-trail");
          node.style.setProperty("--trail-delay", `${i * 24}ms`);
          return node;
        });

        const animateTrail = () => {
          if (effectsAreQuiet()) {
            requestAnimationFrame(animateTrail);
            return;
          }
          trailX += (x - trailX) * 0.22;
          trailY += (y - trailY) * 0.22;
          trails.forEach((node, index) => {
            const drift = index * 0.9;
            moveTo(node, trailX - 4 - drift, trailY - 4 - drift);
          });
          requestAnimationFrame(animateTrail);
        };
        animateTrail();
      }
    }

    window.addEventListener("pointermove", (event) => {
      if (effectsAreQuiet()) return;
      x = event.clientX;
      y = event.clientY;
      root.style.setProperty("--mx", `${x}px`);
      root.style.setProperty("--my", `${y}px`);
      moveTo(glow, x - 240, y - 240);
      moveTo(dot, x - 4, y - 4);
    }, { passive: true });

    document.addEventListener("pointermove", (event) => {
      const card = event.target.closest(cards);
      if (!card || reducedMotion || coarsePointer || narrowScreen || effectsAreQuiet()) return;
      const rect = card.getBoundingClientRect();
      const px = event.clientX - rect.left;
      const py = event.clientY - rect.top;
      const rx = ((py / rect.height) - 0.5) * -5;
      const ry = ((px / rect.width) - 0.5) * 5;
      card.style.setProperty("--px", `${px}px`);
      card.style.setProperty("--py", `${py}px`);
      card.style.setProperty("--rx", `${rx}deg`);
      card.style.setProperty("--ry", `${ry}deg`);
      card.classList.add("is-tilting");
    }, { passive: true });

    document.addEventListener("pointerout", (event) => {
      const card = event.target.closest(interactive);
      if (card) card.classList.remove("is-tilting");
    }, { passive: true });

    document.addEventListener("pointerdown", (event) => {
      const node = event.target.closest(interactive);
      if (event.target.closest("input[type='file'], .file-preview, .upload-container") || String(event.target.innerText || "").includes("上传")) {
        quietEffects(2600);
      }
      if (!node) {
        makeBurst(event.clientX, event.clientY);
        return;
      }
      if (reducedMotion || coarsePointer) return;
      const rect = node.getBoundingClientRect();
      const ripple = document.createElement("span");
      ripple.className = "interaction-ripple";
      ripple.style.left = `${event.clientX - rect.left}px`;
      ripple.style.top = `${event.clientY - rect.top}px`;
      node.appendChild(ripple);
      node.classList.add("is-pressing");
      window.setTimeout(() => {
        ripple.remove();
        node.classList.remove("is-pressing");
      }, 620);
    }, { passive: true });

    document.addEventListener("change", (event) => {
      if (event.target && event.target.matches && event.target.matches("input[type='file']")) {
        quietEffects(3400);
      }
    }, true);

    const setupBorderGlow = () => {
      document.querySelectorAll(cards).forEach((node) => {
        if (node.querySelector(":scope > .border-glow-layer")) return;
        const layer = document.createElement("span");
        layer.className = "border-glow-layer";
        node.prepend(layer);
      });
    };
    setupBorderGlow();
    window.setTimeout(setupBorderGlow, 1000);

    const setupPixelCards = () => {
      if (reducedMotion) return;
      document.querySelectorAll(".pixel-card,.control-card,.result-card,.ai-card,.about-card,.bug-card,.hero-proof,.feature-tile").forEach((card) => {
        if (card.querySelector(":scope > .pixel-canvas")) return;
        const canvas = document.createElement("canvas");
        canvas.className = "pixel-canvas";
        card.prepend(canvas);
        card.classList.add("pixel-card-enhanced");
        const ctx = canvas.getContext("2d");
        if (!ctx) return;
        let pixels = [];
        let raf = 0;
        let mode = "out";
        const colors = ["rgba(224,242,254,.88)", "rgba(125,211,252,.72)", "rgba(56,189,248,.64)"];
        const rebuild = () => {
          const rect = card.getBoundingClientRect();
          const dpr = Math.min(window.devicePixelRatio || 1, 1.4);
          canvas.width = Math.max(1, Math.floor(rect.width * dpr));
          canvas.height = Math.max(1, Math.floor(rect.height * dpr));
          canvas.style.width = `${rect.width}px`;
          canvas.style.height = `${rect.height}px`;
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          pixels = [];
          const gap = 11;
          for (let xPos = 0; xPos < rect.width; xPos += gap) {
            for (let yPos = 0; yPos < rect.height; yPos += gap) {
              const dx = xPos - rect.width / 2;
              const dy = yPos - rect.height / 2;
              pixels.push({
                x: xPos,
                y: yPos,
                size: 0,
                max: 0.7 + Math.random() * 1.7,
                delay: Math.sqrt(dx * dx + dy * dy) * 0.018,
                tick: 0,
                color: colors[Math.floor(Math.random() * colors.length)],
              });
            }
          }
        };
        const animate = () => {
          ctx.clearRect(0, 0, canvas.width, canvas.height);
          let active = false;
          pixels.forEach((pixel) => {
            pixel.tick += 0.9;
            if (pixel.tick < pixel.delay) {
              active = true;
              return;
            }
            if (mode === "in") {
              pixel.size += (pixel.max - pixel.size) * 0.16;
            } else {
              pixel.size += (0 - pixel.size) * 0.12;
            }
            if (pixel.size > 0.05) {
              active = true;
              ctx.fillStyle = pixel.color;
              ctx.fillRect(pixel.x, pixel.y, pixel.size, pixel.size);
            }
          });
          if (active) raf = requestAnimationFrame(animate);
        };
        const start = (nextMode) => {
          mode = nextMode;
          pixels.forEach((pixel) => { pixel.tick = 0; });
          cancelAnimationFrame(raf);
          raf = requestAnimationFrame(animate);
        };
        rebuild();
        new ResizeObserver(rebuild).observe(card);
        card.addEventListener("mouseenter", () => start("in"));
        card.addEventListener("mouseleave", () => start("out"));
        card.addEventListener("focusin", () => start("in"));
        card.addEventListener("focusout", () => start("out"));
      });
    };
    setupPixelCards();
    window.setTimeout(setupPixelCards, 1000);

    const setupSplitText = () => {
      const splitOne = (element) => {
        if (!element || element.dataset.splitReady === "true") return;
        const html = element.innerHTML;
        const parts = html.split(/<br\s*\/?>/i);
        element.innerHTML = parts.map((part, partIndex) => {
          const temp = document.createElement("span");
          temp.innerHTML = part;
          const text = temp.textContent || "";
          const chars = Array.from(text).map((char, index) => {
            if (char === " ") return " ";
            const offset = partIndex * 24 + index;
            return `<span class="split-char" style="--split-i:${offset}">${char}</span>`;
          }).join("");
          return partIndex === 0 ? chars : `<br>${chars}`;
        }).join("");
        element.dataset.splitReady = "true";
        element.classList.add("split-parent");
      };

      const targets = Array.from(document.querySelectorAll(".hero h1, .page-hero h1"));
      targets.forEach(splitOne);
      if (reducedMotion || !("IntersectionObserver" in window)) {
        targets.forEach((node) => node.classList.add("split-active"));
        return;
      }
      const splitObserver = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            entry.target.classList.add("split-active");
            splitObserver.unobserve(entry.target);
          }
        });
      }, { threshold: 0.28, rootMargin: "-80px 0px" });
      targets.forEach((node) => splitObserver.observe(node));
    };
    setupSplitText();
    window.setTimeout(setupSplitText, 900);

    const setupScrollReveal = () => {
      const splitReveal = (node) => {
        if (!node || node.dataset.scrollRevealReady === "true") return;
        const text = (node.textContent || "").trim();
        if (!text) return;
        const tokens = [];
        let latin = "";
        const flush = () => {
          if (latin) {
            tokens.push({ text: latin, space: false });
            latin = "";
          }
        };
        Array.from(text).forEach((char) => {
          if (/\\s/.test(char)) {
            flush();
            tokens.push({ text: char, space: true });
            return;
          }
          if (/[\\u3400-\\u9fff]/.test(char)) {
            flush();
            tokens.push({ text: char, space: false });
            return;
          }
          latin += char;
        });
        flush();
        let index = 0;
        node.innerHTML = tokens.map((token) => {
          if (token.space) return token.text;
          const current = index++;
          return `<span class="word" style="--word-i:${current}">${token.text}</span>`;
        }).join("");
        node.dataset.scrollRevealReady = "true";
      };

      const reveals = Array.from(document.querySelectorAll(".scroll-reveal-text"));
      reveals.forEach(splitReveal);
      const containers = reveals.map((node) => node.closest(".scroll-reveal")).filter(Boolean);
      if (reducedMotion || !("IntersectionObserver" in window)) {
        containers.forEach((node) => node.classList.add("is-visible"));
        return;
      }
      const revealObserver = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (!entry.isIntersecting) return;
          entry.target.classList.add("is-visible");
          revealObserver.unobserve(entry.target);
        });
      }, { threshold: 0.22, rootMargin: "-80px 0px" });
      containers.forEach((node) => revealObserver.observe(node));
    };
    setupScrollReveal();
    window.setTimeout(setupScrollReveal, 900);

    const setupCircularGallery = () => {
      const gallery = document.querySelector(".dataset-gallery");
      if (!gallery || gallery.dataset.ready === "true") return;
      const items = Array.from(gallery.querySelectorAll(".gallery-card"));
      if (!items.length) return;
      gallery.dataset.ready = "true";

      let current = 0;
      let target = 0;
      let isDown = false;
      let startX = 0;
      let startTarget = 0;
      const spacing = () => Math.min(Math.max(gallery.clientWidth * 0.2, 156), 260);
      const wrap = (value) => {
        const length = items.length;
        return ((value + length / 2) % length + length) % length - length / 2;
      };

      const renderGallery = () => {
        if (!effectsAreQuiet()) {
          current += (target - current) * 0.075;
        }
        const gap = spacing();
        items.forEach((item, index) => {
          const offset = wrap(index - current);
          const abs = Math.abs(offset);
          const xPos = offset * gap;
          const scale = Math.max(0.72, 1 - abs * 0.08);
          const rotate = offset * -7;
          const depth = -abs * 42;
          const opacity = Math.max(0.24, 1 - abs * 0.18);
          item.style.transform = `translate3d(calc(-50% + ${xPos}px), -50%, ${depth}px) rotateY(${rotate}deg) scale(${scale})`;
          item.style.opacity = opacity.toFixed(3);
          item.style.zIndex = String(100 - Math.round(abs * 10));
          item.classList.toggle("is-center", abs < 0.48);
        });
        requestAnimationFrame(renderGallery);
      };

      gallery.addEventListener("pointerdown", (event) => {
        isDown = true;
        startX = event.clientX;
        startTarget = target;
        gallery.setPointerCapture(event.pointerId);
        gallery.classList.add("is-dragging");
      });

      gallery.addEventListener("pointermove", (event) => {
        if (!isDown) return;
        const delta = event.clientX - startX;
        target = startTarget - delta / spacing();
      });

      const stopDrag = (event) => {
        if (!isDown) return;
        isDown = false;
        gallery.classList.remove("is-dragging");
        try { gallery.releasePointerCapture(event.pointerId); } catch (_) {}
        target = Math.round(target);
      };
      gallery.addEventListener("pointerup", stopDrag);
      gallery.addEventListener("pointercancel", stopDrag);

      gallery.addEventListener("wheel", (event) => {
        event.preventDefault();
        target += (Math.abs(event.deltaX) > Math.abs(event.deltaY) ? event.deltaX : event.deltaY) / 420;
      }, { passive: false });

      gallery.addEventListener("keydown", (event) => {
        if (event.key === "ArrowRight") {
          event.preventDefault();
          target += 1;
        }
        if (event.key === "ArrowLeft") {
          event.preventDefault();
          target -= 1;
        }
      });

      renderGallery();
    };
    setupCircularGallery();
    window.setTimeout(setupCircularGallery, 1000);

    const setupFeatureSwap = () => {
      const swap = document.querySelector(".feature-swap");
      if (!swap || swap.dataset.ready === "true") return;
      const cards = Array.from(swap.querySelectorAll(".swap-card"));
      if (!cards.length) return;
      swap.dataset.ready = "true";
      let active = 0;
      const render = () => {
        cards.forEach((card, index) => {
          const offset = (index - active + cards.length) % cards.length;
          card.style.setProperty("--swap-offset", offset);
          card.classList.toggle("is-active", offset === 0);
        });
      };
      render();
      window.setInterval(() => {
        if (effectsAreQuiet() || reducedMotion) return;
        active = (active + 1) % cards.length;
        render();
      }, 5000);
      swap.querySelectorAll("[data-swap-next]").forEach((button) => {
        button.addEventListener("click", () => {
          active = (active + 1) % cards.length;
          render();
        });
      });
    };
    setupFeatureSwap();
    window.setTimeout(setupFeatureSwap, 1000);

    const setupBugFeedback = () => {
      const modal = document.querySelector(".bug-modal");
      if (!modal) return;
      if (modal.parentElement !== document.body) document.body.appendChild(modal);
      const close = () => {
        document.body.classList.remove("bug-open");
        document.querySelectorAll("[data-bug-open]").forEach((button) => {
          button.setAttribute("aria-expanded", "false");
        });
      };
      const open = () => {
        document.body.classList.add("bug-open");
        document.querySelectorAll("[data-bug-open]").forEach((button) => {
          button.setAttribute("aria-expanded", "true");
        });
      };
      window.__roadBugFeedback = { open, close };
      if (window.__roadBugFeedbackDelegated) return;
      window.__roadBugFeedbackDelegated = true;
      document.addEventListener("click", (event) => {
        const trigger = event.target.closest("[data-bug-open]");
        if (trigger) {
          event.preventDefault();
          event.stopPropagation();
          document.body.classList.contains("bug-open") ? close() : open();
          return;
        }
        if (!document.body.classList.contains("bug-open")) return;
        if (event.target.closest(".bug-card")) return;
        close();
      }, true);
      document.addEventListener("keydown", (event) => {
        if (event.key === "Escape" && window.__roadBugFeedback) window.__roadBugFeedback.close();
      });
    };
    setupBugFeedback();
    window.setTimeout(setupBugFeedback, 1000);
    window.setTimeout(setupBugFeedback, 2200);

    const setupNavState = () => {
      const normalizePath = (value) => {
        const clean = String(value || "/").split("?")[0].replace(/\/+$/, "");
        return clean || "/";
      };
      const path = normalizePath(window.location.pathname || "/");
      const nav = document.querySelector(".nav-links");
      const links = Array.from(document.querySelectorAll(".nav-links a"));
      let activeNode = null;
      links.forEach((link) => {
        const href = normalizePath(link.getAttribute("href") || "");
        const active = href === path || (href !== "/" && path.startsWith(href));
        link.classList.toggle("is-active", active);
        if (active) link.setAttribute("aria-current", "page");
        if (!active) link.removeAttribute("aria-current");
        if (active) activeNode = link;
      });
      if (!nav) return;
      nav.__activeNode = activeNode;
      const setPill = (node) => {
        if (!node) {
          nav.style.setProperty("--nav-pill-opacity", "0");
          return;
        }
        const navRect = nav.getBoundingClientRect();
        const rect = node.getBoundingClientRect();
        nav.style.setProperty("--nav-pill-x", `${rect.left - navRect.left}px`);
        nav.style.setProperty("--nav-pill-y", `${rect.top - navRect.top}px`);
        nav.style.setProperty("--nav-pill-w", `${rect.width}px`);
        nav.style.setProperty("--nav-pill-h", `${rect.height}px`);
        nav.style.setProperty("--nav-pill-opacity", "1");
      };
      const navItems = Array.from(nav.querySelectorAll("a,button"));
      window.requestAnimationFrame(() => setPill(activeNode));
      if (nav.dataset.pillReady !== "true") {
        nav.dataset.pillReady = "true";
        navItems.forEach((node) => {
          node.addEventListener("mouseenter", () => setPill(node));
          node.addEventListener("focus", () => setPill(node));
        });
        nav.addEventListener("mouseleave", () => setPill(nav.__activeNode));
        nav.addEventListener("focusout", (event) => {
          if (!nav.contains(event.relatedTarget)) setPill(nav.__activeNode);
        });
        window.addEventListener("resize", () => setPill(nav.__activeNode), { passive: true });
      }
    };
    setupNavState();
    window.setTimeout(setupNavState, 450);
    window.setTimeout(setupNavState, 1200);

    const setupAdviceDock = () => {
      const stack = document.querySelector(".advice-stack");
      if (!stack || document.querySelector(".ai-fab")) return;
      let advicePending = false;
      let notifyTimer = 0;
      let lastAdviceSignature = stack.innerText.trim();

      const fab = document.createElement("button");
      fab.type = "button";
      fab.className = "ai-fab";
      fab.setAttribute("aria-label", "打开 AI 处置建议");
      fab.innerHTML = "<span>AI</span>";
      document.body.appendChild(fab);

      const clamp = (value, min, max) => Math.min(Math.max(value, min), max);
      const applyFabPosition = (left, top) => {
        const margin = 14;
        const size = fab.offsetWidth || 58;
        const nextLeft = clamp(left, margin, window.innerWidth - size - margin);
        const nextTop = clamp(top, margin, window.innerHeight - size - margin);
        fab.style.left = `${nextLeft}px`;
        fab.style.top = `${nextTop}px`;
        fab.style.right = "auto";
        fab.style.bottom = "auto";
        window.localStorage.setItem("roadDefectAiFab", JSON.stringify({ left: nextLeft, top: nextTop }));
      };
      const restoreFabPosition = () => {
        try {
          const saved = JSON.parse(window.localStorage.getItem("roadDefectAiFab") || "null");
          if (saved && Number.isFinite(saved.left) && Number.isFinite(saved.top)) {
            applyFabPosition(saved.left, saved.top);
          }
        } catch (_) {}
      };
      restoreFabPosition();
      window.addEventListener("resize", () => {
        const rect = fab.getBoundingClientRect();
        applyFabPosition(rect.left, rect.top);
      }, { passive: true });

      const toggleAdvice = () => {
        document.body.classList.toggle("ai-open");
        fab.classList.remove("has-update");
      };

      stack.addEventListener("click", (event) => {
        const modeButton = event.target.closest("[data-ai-mode]");
        if (!modeButton) return;
        event.preventDefault();
        const mode = modeButton.getAttribute("data-ai-mode");
        stack.classList.toggle("chat-mode", mode === "chat");
        stack.classList.toggle("advice-mode", mode !== "chat");
        stack.querySelectorAll("[data-ai-mode]").forEach((button) => {
          button.classList.toggle("is-active", button === modeButton);
        });
      });

      let drag = null;
      fab.addEventListener("pointerdown", (event) => {
        if (event.button !== 0) return;
        event.preventDefault();
        event.stopPropagation();
        const rect = fab.getBoundingClientRect();
        drag = {
          id: event.pointerId,
          startX: event.clientX,
          startY: event.clientY,
          left: rect.left,
          top: rect.top,
          moved: false,
        };
        fab.setPointerCapture(event.pointerId);
        fab.classList.add("is-dragging");
      });

      fab.addEventListener("pointermove", (event) => {
        if (!drag || drag.id !== event.pointerId) return;
        const dx = event.clientX - drag.startX;
        const dy = event.clientY - drag.startY;
        if (Math.abs(dx) + Math.abs(dy) > 5) drag.moved = true;
        applyFabPosition(drag.left + dx, drag.top + dy);
      });

      fab.addEventListener("pointerup", (event) => {
        if (!drag || drag.id !== event.pointerId) return;
        const shouldToggle = !drag.moved;
        fab.releasePointerCapture(event.pointerId);
        fab.classList.remove("is-dragging");
        drag = null;
        if (shouldToggle) toggleAdvice();
      });

      fab.addEventListener("keydown", (event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          toggleAdvice();
        }
      });

      stack.addEventListener("click", (event) => {
        if (event.target.closest(".advice-dock-close")) {
          document.body.classList.remove("ai-open");
          fab.classList.remove("has-update");
        }
      });

      document.addEventListener("click", (event) => {
        if (document.body.classList.contains("ai-open") && !event.target.closest(".advice-stack") && !event.target.closest(".ai-fab")) {
          document.body.classList.remove("ai-open");
          fab.classList.remove("has-update");
        }
        const button = event.target.closest("button");
        if (!button || button.closest(".ai-fab") || button.closest(".advice-dock-close")) return;
        if (!button.innerText.includes("运行")) return;
        quietEffects(3200);
        advicePending = true;
        fab.classList.remove("has-update");
        document.body.classList.add("ai-busy");
      }, true);

      const notifyIfResultReady = () => {
        window.clearTimeout(notifyTimer);
        notifyTimer = window.setTimeout(() => {
          const signature = stack.innerText.trim();
          const hasAdviceResult = !!stack.querySelector(".advice-grid");
          const stillGenerating = !!document.querySelector(".generating, [aria-busy='true']");
          if (stillGenerating || signature === lastAdviceSignature) return;
          if (!hasAdviceResult) {
            lastAdviceSignature = signature;
            advicePending = false;
            document.body.classList.remove("ai-busy");
            return;
          }
          lastAdviceSignature = signature;
          advicePending = false;
          document.body.classList.remove("ai-busy");
          fab.classList.add("has-update");
          document.body.classList.add("ai-ready");
          const rect = fab.getBoundingClientRect();
          makeBurst(rect.left + rect.width / 2, rect.top + rect.height / 2, "background-burst advice-burst");
          window.setTimeout(() => document.body.classList.remove("ai-ready"), 2600);
        }, advicePending ? 620 : 900);
      };

      const observer = new MutationObserver(() => {
        notifyIfResultReady();
      });
      observer.observe(stack, { childList: true, subtree: true, characterData: true });
    };
    setupAdviceDock();
    window.setTimeout(setupAdviceDock, 1200);

    if ("IntersectionObserver" in window && !reducedMotion) {
      const observer = new IntersectionObserver((entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) entry.target.classList.add("is-visible");
        });
      }, { threshold: 0.12 });
      document.querySelectorAll(cards).forEach((node, index) => {
        node.style.setProperty("--motion-i", Math.min(index, 10));
        observer.observe(node);
      });
      const revealVisibleCards = () => {
        document.querySelectorAll(cards).forEach((node) => {
          const rect = node.getBoundingClientRect();
          if (rect.top < window.innerHeight * 1.15 && rect.bottom > -80) {
            node.classList.add("is-visible");
          }
        });
      };
      window.setTimeout(revealVisibleCards, 900);
      window.addEventListener("scroll", revealVisibleCards, { passive: true });
      window.addEventListener("resize", revealVisibleCards, { passive: true });
    } else {
      document.querySelectorAll(cards).forEach((node) => node.classList.add("is-visible"));
    }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init, { once: true });
  } else {
    init();
  }
  window.addEventListener("load", init, { once: true });
  setTimeout(init, 900);
})();
"""

APP_HEAD = f"<script>{APP_JS}</script>"

APP_CSS = """
:root {
    --rd-bg: oklch(0.115 0.025 257);
    --rd-bg-2: oklch(0.155 0.035 257);
    --rd-surface: oklch(0.205 0.034 257);
    --rd-panel: oklch(0.245 0.036 257);
    --rd-panel-2: oklch(0.285 0.04 257);
    --rd-ink: oklch(0.955 0.012 245);
    --rd-muted: oklch(0.74 0.032 248);
    --rd-soft: oklch(0.60 0.035 248);
    --rd-line: oklch(0.36 0.045 252);
    --rd-primary: oklch(0.70 0.14 217);
    --rd-primary-strong: oklch(0.64 0.16 228);
    --rd-accent: oklch(0.76 0.13 188);
    --rd-danger: oklch(0.68 0.18 28);
    --rd-warn: oklch(0.78 0.13 78);
    --rd-success: oklch(0.73 0.14 154);
    --rd-radius: 14px;
    --rd-radius-sm: 10px;
    --rd-shadow: 0 24px 80px rgb(0 0 0 / 0.32);
}

html {
    background: var(--rd-bg);
    scrollbar-color: rgb(94 211 238 / 0.46) rgb(5 10 20 / 0.42);
    scrollbar-width: thin;
}

html,
body {
    min-width: 320px;
}

* {
    scrollbar-color: rgb(94 211 238 / 0.42) rgb(5 10 20 / 0.36);
    scrollbar-width: thin;
}

*::-webkit-scrollbar {
    width: 10px;
    height: 10px;
}

*::-webkit-scrollbar-track {
    background: rgb(5 10 20 / 0.36);
    border-radius: 999px;
}

*::-webkit-scrollbar-thumb {
    min-height: 44px;
    border: 2px solid rgb(5 10 20 / 0.36);
    border-radius: 999px;
    background:
        linear-gradient(180deg, rgb(94 211 238 / 0.58), rgb(80 124 210 / 0.46));
}

*::-webkit-scrollbar-thumb:hover {
    background:
        linear-gradient(180deg, rgb(94 211 238 / 0.82), rgb(80 124 210 / 0.66));
}

*::-webkit-scrollbar-corner,
*::-webkit-scrollbar-button {
    width: 0;
    height: 0;
    background: transparent;
}

body,
.gradio-container {
    background:
        radial-gradient(circle at 12% 0%, rgb(32 97 180 / 0.24), transparent 32rem),
        radial-gradient(circle at 86% 12%, rgb(45 190 210 / 0.16), transparent 30rem),
        linear-gradient(180deg, var(--rd-bg), oklch(0.09 0.025 257)) !important;
    color: var(--rd-ink) !important;
    font-family: ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
}

.gradio-container {
    max-width: none !important;
    min-height: 100dvh;
    overflow-x: hidden;
    position: relative;
}

.nav-holder {
    display: none !important;
}

.gradio-container .main,
.gradio-container .wrap,
.gradio-container .contain {
    width: 100% !important;
    max-width: none !important;
    margin: 0 !important;
    padding: 0 !important;
}

.gradio-container .main {
    min-height: 100dvh;
}

.app-shell {
    width: min(1480px, calc(100vw - 48px)) !important;
    max-width: 1480px !important;
    margin: 0 auto;
    padding: 24px 0 54px;
    position: relative;
    z-index: 1;
}

.route-shell {
    width: min(1760px, calc(100vw - 56px)) !important;
    max-width: 1760px !important;
    padding-bottom: 80px;
}

.app-shell > .gap {
    gap: 0 !important;
}

.ambient-canvas,
.cursor-glow,
.cursor-dot,
.cursor-trail,
.scroll-progress,
.background-burst,
.ai-fab {
    pointer-events: none;
    position: fixed;
    z-index: 20;
}

.ambient-canvas {
    inset: 0;
    z-index: 0;
    opacity: 0.86;
    mix-blend-mode: screen;
}

.dot-field-canvas {
    filter: saturate(1.05);
}

body.effects-quiet .dot-field-canvas {
    opacity: 0.46;
}

body.effects-quiet .cursor-glow,
body.effects-quiet .cursor-dot,
body.effects-quiet .cursor-trail {
    opacity: 0;
}

.cursor-glow {
    width: 480px;
    height: 480px;
    left: 0;
    top: 0;
    border-radius: 999px;
    background: radial-gradient(circle, rgb(80 206 236 / 0.18), rgb(80 206 236 / 0.06) 34%, transparent 66%);
    mix-blend-mode: screen;
    filter: blur(8px);
}

.cursor-dot,
.cursor-trail {
    width: 8px;
    height: 8px;
    left: 0;
    top: 0;
    border-radius: 999px;
    background: var(--rd-accent);
    box-shadow: 0 0 18px rgb(94 211 238 / 0.86);
}

.cursor-trail {
    opacity: 0.24;
    transition: transform 120ms ease-out var(--trail-delay);
}

.scroll-progress {
    inset: 0 auto auto 0;
    width: 100%;
    height: 2px;
    transform-origin: left center;
    transform: scaleX(0);
    background: linear-gradient(90deg, var(--rd-primary), var(--rd-accent));
    animation: scrollProgress linear both;
    animation-timeline: scroll();
}

.background-burst {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    transform: translate(-50%, -50%) scale(0);
    background: rgb(94 211 238 / 0.48);
    box-shadow:
        0 0 34px rgb(94 211 238 / 0.40),
        0 0 96px rgb(94 211 238 / 0.20);
    animation: backgroundBurst 860ms cubic-bezier(.16, 1, .3, 1) forwards;
}

.advice-burst {
    background: rgb(118 239 214 / 0.62);
}

.top-nav {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 18px;
    margin-bottom: 28px;
    padding: 12px 14px;
    border: 1px solid rgb(255 255 255 / 0.12);
    border-radius: var(--rd-radius);
    background: rgb(10 17 30 / 0.72);
    box-shadow: 0 1px 0 rgb(255 255 255 / 0.08) inset;
    backdrop-filter: blur(18px);
    position: sticky;
    top: 16px;
    z-index: 50;
    transform-style: preserve-3d;
}

.route-shell .top-nav {
    margin-bottom: 34px;
}

.brand-lockup {
    display: flex;
    align-items: center;
    gap: 12px;
    color: var(--rd-ink);
    text-decoration: none;
}

.brand-mark {
    width: 38px;
    height: 38px;
    border-radius: 12px;
    display: grid;
    place-items: center;
    color: oklch(0.13 0.03 257);
    font-weight: 850;
    background:
        linear-gradient(135deg, var(--rd-accent), var(--rd-primary));
    box-shadow: 0 14px 36px rgb(44 164 214 / 0.32);
}

.brand-text strong {
    display: block;
    font-size: 15px;
    letter-spacing: 0;
}

.brand-text span,
.nav-meta,
.hero-kicker,
.panel-kicker,
.metric span,
.empty-state span {
    color: var(--rd-muted);
    font-size: 12px;
    letter-spacing: 0.02em;
}

.nav-links {
    position: relative;
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: nowrap;
    justify-content: flex-end;
    min-width: 0;
    padding: 4px;
    border: 1px solid rgb(255 255 255 / 0.08);
    border-radius: 999px;
    background: rgb(255 255 255 / 0.035);
    overflow-x: auto;
    scrollbar-width: none;
}

.nav-links::-webkit-scrollbar {
    display: none;
}

.nav-links::before {
    content: "";
    position: absolute;
    left: var(--nav-pill-x, 4px);
    top: var(--nav-pill-y, 4px);
    width: var(--nav-pill-w, 0px);
    height: var(--nav-pill-h, 32px);
    border-radius: 999px;
    opacity: var(--nav-pill-opacity, 0);
    background:
        radial-gradient(circle at 28% 18%, rgb(255 255 255 / 0.34), transparent 34%),
        linear-gradient(135deg, var(--rd-primary), var(--rd-accent));
    box-shadow: 0 12px 32px rgb(44 164 214 / 0.28);
    pointer-events: none;
    transition:
        left 260ms cubic-bezier(.16, 1, .3, 1),
        top 260ms cubic-bezier(.16, 1, .3, 1),
        width 260ms cubic-bezier(.16, 1, .3, 1),
        height 260ms cubic-bezier(.16, 1, .3, 1),
        opacity 160ms ease;
}

.nav-links a,
.nav-links button,
.cta-row a {
    position: relative;
    z-index: 1;
    overflow: hidden;
    color: var(--rd-ink);
    text-decoration: none;
    border-radius: 999px;
    border: 1px solid transparent;
    background: transparent;
    padding: 9px 14px;
    white-space: nowrap;
    font-size: 14px;
    line-height: 1;
    font-family: inherit;
    cursor: pointer;
    transition: transform 180ms ease, border-color 180ms ease, background 180ms ease;
}

.nav-links a:hover,
.nav-links button:hover,
.nav-links a.is-active,
.cta-row a:hover {
    transform: translateY(-1px);
    border-color: transparent;
    background: transparent;
}

.nav-links a.is-active {
    color: oklch(0.12 0.03 257);
    background: transparent;
    box-shadow: none;
}

.nav-links a:hover,
.nav-links button:hover,
.nav-links a:focus-visible,
.nav-links button:focus-visible {
    color: oklch(0.12 0.03 257);
}

.cta-row a {
    border-color: rgb(255 255 255 / 0.12);
    background: rgb(255 255 255 / 0.045);
}

.cta-row {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 26px;
}

.cta-row .primary-link {
    background: linear-gradient(135deg, var(--rd-primary), var(--rd-accent));
    border-color: transparent;
    color: oklch(0.12 0.03 257);
    font-weight: 780;
    box-shadow: 0 18px 44px rgb(44 164 214 / 0.30);
}

.bug-modal {
    position: fixed;
    inset: 0;
    z-index: 120;
    display: grid;
    place-items: center;
    padding: 24px;
    background: rgb(2 6 14 / 0.58);
    opacity: 0;
    pointer-events: none;
    backdrop-filter: blur(10px);
    transition: opacity 180ms ease;
}

body.bug-open .bug-modal {
    opacity: 1;
    pointer-events: auto;
}

.bug-card {
    width: min(440px, calc(100vw - 42px));
    padding: 26px;
    transform: translateY(14px) scale(0.98);
    transition: transform 220ms cubic-bezier(.16, 1, .3, 1);
}

body.bug-open .bug-card {
    opacity: 1;
    transform: translateY(0) scale(1);
}

.bug-card span,
.about-card span {
    display: inline-flex;
    margin-bottom: 12px;
    color: var(--rd-accent);
    font-size: 13px;
    font-weight: 760;
}

.bug-card strong {
    display: block;
    font-size: 30px;
}

.bug-card p {
    color: var(--rd-muted);
    line-height: 1.7;
}

.bug-card a {
    display: inline-flex;
    margin-top: 6px;
    padding: 10px 13px;
    border-radius: 999px;
    color: oklch(0.12 0.03 257);
    background: linear-gradient(135deg, var(--rd-primary), var(--rd-accent));
    font-weight: 820;
    text-decoration: none;
}

.bug-close {
    position: absolute;
    top: 16px;
    right: 16px;
    width: 34px;
    height: 34px;
    border-radius: 999px;
    border: 1px solid rgb(255 255 255 / 0.13);
    background: rgb(255 255 255 / 0.06);
    color: var(--rd-ink);
    cursor: pointer;
}

.hero {
    display: grid;
    grid-template-columns: minmax(0, 1.05fr) minmax(420px, 0.95fr);
    gap: 42px;
    align-items: center;
    min-height: min(760px, calc(100dvh - 130px));
    padding-top: 18px;
}

.hero h1 {
    margin: 14px 0 18px;
    max-width: 10em;
    font-size: clamp(48px, 7vw, 92px);
    line-height: 0.96;
    letter-spacing: -0.035em;
    text-wrap: balance;
}

.split-parent .split-char {
    display: inline-block;
    opacity: 0;
    transform: translate3d(0, 0.72em, 0) rotateX(18deg);
    transform-origin: 50% 100%;
    filter: blur(7px);
    transition:
        opacity 760ms cubic-bezier(.16, 1, .3, 1),
        transform 760ms cubic-bezier(.16, 1, .3, 1),
        filter 760ms cubic-bezier(.16, 1, .3, 1);
    transition-delay: calc(var(--split-i, 0) * 34ms);
    will-change: transform, opacity, filter;
}

.split-parent.split-active .split-char {
    opacity: 1;
    transform: translate3d(0, 0, 0) rotateX(0deg);
    filter: blur(0);
}

.hero p {
    max-width: 63ch;
    color: var(--rd-muted);
    font-size: 18px;
    line-height: 1.72;
    text-wrap: pretty;
}

.hero-grid {
    display: grid;
    grid-template-columns: repeat(3, minmax(0, 1fr));
    gap: 12px;
    margin-top: 34px;
}

.hero-proof,
.feature-tile,
.swap-card,
.result-card,
.control-card,
.ai-card,
.page-panel,
.about-card,
.bug-card {
    position: relative;
    overflow: hidden;
    border: 1px solid rgb(255 255 255 / 0.11);
    border-radius: var(--rd-radius);
    background:
        linear-gradient(180deg, rgb(255 255 255 / 0.075), rgb(255 255 255 / 0.035)),
        var(--rd-surface);
    box-shadow: 0 1px 0 rgb(255 255 255 / 0.07) inset;
    transform-style: preserve-3d;
    opacity: 0;
    transform: translate3d(0, 34px, 0) scale(0.985);
    isolation: isolate;
    will-change: transform;
    transition:
        opacity 520ms cubic-bezier(.16, 1, .3, 1),
        transform 520ms cubic-bezier(.16, 1, .3, 1),
        border-color 200ms ease,
        box-shadow 200ms ease,
        background 200ms ease;
}

.hero-proof:not(.is-visible),
.feature-tile:not(.is-visible),
.swap-card:not(.is-visible),
.result-card:not(.is-visible),
.control-card:not(.is-visible),
.ai-card:not(.is-visible),
.page-panel:not(.is-visible),
.about-card:not(.is-visible),
.bug-card:not(.is-visible) {
    transition-delay: calc(var(--motion-i, 0) * 34ms), calc(var(--motion-i, 0) * 34ms), 0ms, 0ms, 0ms;
}

.hero-proof.is-visible,
.feature-tile.is-visible,
.swap-card.is-visible,
.result-card.is-visible,
.control-card.is-visible,
.ai-card.is-visible,
.about-card.is-visible,
.bug-card.is-visible,
.page-hero.is-visible,
.top-nav.is-visible {
    opacity: 1;
    transform: translate3d(0, 0, 0) scale(1);
}

.route-workspace > .control-card:not(.is-visible) {
    transform: translate3d(-28px, 18px, 0) scale(0.99);
}

.route-workspace > .result-stack > .result-card:not(.is-visible) {
    transform: translate3d(30px, 8px, 0) scale(0.99);
}

.route-workspace .advice-stack .ai-card {
    opacity: 1;
    transform: none;
}

.hero-proof::before,
.feature-tile::before,
.swap-card::before,
.result-card::before,
.control-card::before,
.ai-card::before,
.about-card::before,
.bug-card::before,
.top-nav::before,
.page-hero::before {
    content: "";
    position: absolute;
    inset: 0;
    border-radius: inherit;
    background:
        radial-gradient(circle at var(--px, 50%) var(--py, 50%), rgb(94 211 238 / 0.20), transparent 24%),
        linear-gradient(135deg, rgb(255 255 255 / 0.10), transparent 38%);
    opacity: 0;
    transition: opacity 180ms ease;
    pointer-events: none;
}

.hero-proof::after,
.feature-tile::after,
.swap-card::after,
.result-card::after,
.control-card::after,
.ai-card::after,
.about-card::after,
.bug-card::after {
    content: "";
    position: absolute;
    left: -20%;
    right: -20%;
    top: 0;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgb(94 211 238 / 0.62), transparent);
    transform: translateX(-45%);
    opacity: 0.55;
    animation: railSweep 4.6s ease-in-out infinite;
    pointer-events: none;
}

.control-card::after {
    opacity: 0.75;
}

.ai-card::after {
    animation-delay: 0.7s;
}

.result-card::after {
    animation-delay: 1.2s;
}

.is-tilting {
    transform: perspective(1100px) rotateX(var(--rx, 0deg)) rotateY(var(--ry, 0deg)) translateY(-4px) scale(1.006);
    border-color: rgb(94 211 238 / 0.32);
    box-shadow:
        0 28px 92px rgb(0 0 0 / 0.42),
        0 0 0 1px rgb(94 211 238 / 0.16) inset,
        0 0 46px rgb(94 211 238 / 0.10);
}

.is-tilting::before {
    opacity: 1;
}

.control-card:hover,
.result-card:hover,
.ai-card:hover,
.feature-tile:hover,
.swap-card:hover,
.hero-proof:hover,
.scanner-scene:hover,
.page-hero:hover,
.about-card:hover,
.bug-card:hover {
    transform: translateY(-4px) scale(1.004);
    border-color: rgb(94 211 238 / 0.28);
    box-shadow:
        0 26px 86px rgb(0 0 0 / 0.38),
        0 0 0 1px rgb(94 211 238 / 0.12) inset;
}

.control-card:hover::before,
.result-card:hover::before,
.ai-card:hover::before,
.feature-tile:hover::before,
.swap-card:hover::before,
.hero-proof:hover::before,
.scanner-scene:hover::before,
.page-hero:hover::before,
.about-card:hover::before,
.bug-card:hover::before {
    opacity: 1;
}

.border-glow-layer {
    position: absolute;
    inset: 0;
    z-index: 0;
    border-radius: inherit;
    pointer-events: none;
    opacity: 0;
    background:
        radial-gradient(120px circle at var(--px, 50%) var(--py, 50%), rgb(192 132 252 / 0.25), transparent 38%),
        conic-gradient(from 180deg at 50% 50%, rgb(192 132 252 / 0.0), rgb(56 189 248 / 0.34), rgb(244 114 182 / 0.24), rgb(192 132 252 / 0.0));
    mask:
        linear-gradient(#000 0 0) content-box,
        linear-gradient(#000 0 0);
    -webkit-mask:
        linear-gradient(#000 0 0) content-box,
        linear-gradient(#000 0 0);
    padding: 1px;
    -webkit-mask-composite: xor;
    mask-composite: exclude;
    transition: opacity 180ms ease;
}

.is-tilting > .border-glow-layer,
.control-card:hover > .border-glow-layer,
.result-card:hover > .border-glow-layer,
.ai-card:hover > .border-glow-layer,
.swap-card:hover > .border-glow-layer,
.feature-tile:hover > .border-glow-layer,
.hero-proof:hover > .border-glow-layer,
.page-hero:hover > .border-glow-layer,
.dataset-gallery:hover > .border-glow-layer,
.gallery-card:hover > .border-glow-layer,
.about-card:hover > .border-glow-layer,
.bug-card:hover > .border-glow-layer {
    opacity: 1;
}

.pixel-canvas {
    position: absolute;
    inset: 0;
    z-index: 1;
    width: 100%;
    height: 100%;
    pointer-events: none;
    opacity: 0.42;
}

.pixel-card > :not(.pixel-canvas):not(.border-glow-layer),
.pixel-card-enhanced > :not(.pixel-canvas):not(.border-glow-layer) {
    position: relative;
    z-index: 2;
}

.card-depth-scene {
    position: absolute;
    right: 12px;
    top: 12px;
    z-index: 0;
    width: 150px;
    height: 104px;
    pointer-events: none;
    opacity: 0.42;
    perspective: 520px;
    transform: translateZ(0);
}

.control-card > .card-depth-scene,
.result-card > .card-depth-scene,
.ai-card > .card-depth-scene,
.about-card > .card-depth-scene,
.hero-proof > .card-depth-scene {
    display: none;
}

.depth-road {
    position: absolute;
    inset: 24px 2px 2px;
    border-radius: 18px 18px 6px 6px;
    transform: rotateX(64deg) rotateZ(-8deg);
    transform-origin: bottom;
    background:
        linear-gradient(90deg, transparent 48%, rgb(255 255 255 / 0.22) 49%, rgb(255 255 255 / 0.20) 51%, transparent 52%),
        repeating-linear-gradient(90deg, rgb(94 211 238 / 0.22) 0 1px, transparent 1px 22px),
        repeating-linear-gradient(0deg, rgb(94 211 238 / 0.17) 0 1px, transparent 1px 18px),
        linear-gradient(180deg, rgb(44 68 96 / 0.80), rgb(8 15 28 / 0.92));
    box-shadow: 0 -12px 42px rgb(94 211 238 / 0.18);
}

.depth-scan {
    position: absolute;
    left: 10px;
    right: 10px;
    bottom: 22px;
    height: 5px;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, rgb(94 211 238 / 0.92), transparent);
    filter: blur(0.2px);
    transform: rotateZ(-8deg);
    animation: depthScan 3.2s ease-in-out infinite;
}

.hero-proof {
    padding: 15px;
}

.hero-proof strong {
    display: block;
    margin-top: 4px;
    font-size: 22px;
}

.scanner-scene {
    position: relative;
    min-height: 520px;
    border: 1px solid rgb(255 255 255 / 0.10);
    border-radius: 24px;
    overflow: hidden;
    background:
        radial-gradient(circle at 50% 18%, rgb(90 190 255 / 0.24), transparent 22rem),
        linear-gradient(180deg, oklch(0.23 0.04 255), oklch(0.12 0.03 257));
    box-shadow: var(--rd-shadow);
    perspective: 900px;
}

.road-plane {
    position: absolute;
    left: 8%;
    right: 8%;
    bottom: 5%;
    height: 68%;
    border-radius: 28px 28px 0 0;
    transform: rotateX(64deg);
    transform-origin: bottom;
    background:
        linear-gradient(90deg, transparent 48%, rgb(255 255 255 / 0.16) 49%, rgb(255 255 255 / 0.16) 51%, transparent 52%),
        repeating-linear-gradient(0deg, rgb(94 211 238 / 0.20) 0 1px, transparent 1px 42px),
        repeating-linear-gradient(90deg, rgb(94 211 238 / 0.14) 0 1px, transparent 1px 56px),
        linear-gradient(180deg, rgb(30 42 66 / 0.95), rgb(12 18 30 / 0.98));
    box-shadow: 0 -10px 80px rgb(94 211 238 / 0.18);
}

.scan-band {
    position: absolute;
    left: 8%;
    right: 8%;
    top: 18%;
    height: 22px;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, rgb(94 211 238 / 0.85), transparent);
    filter: blur(0.4px);
    animation: scanY 3.4s ease-in-out infinite;
}

.scan-card {
    position: absolute;
    width: 180px;
    padding: 14px;
    border-radius: 16px;
    border: 1px solid rgb(94 211 238 / 0.28);
    background: rgb(8 16 29 / 0.72);
    backdrop-filter: blur(12px);
    box-shadow: 0 20px 44px rgb(0 0 0 / 0.28);
}

.scan-card strong {
    display: block;
    font-size: 18px;
    margin-bottom: 4px;
}

.scan-card span {
    color: var(--rd-muted);
    font-size: 12px;
}

.scan-card.one {
    top: 18%;
    left: 8%;
}

.scan-card.two {
    right: 7%;
    bottom: 16%;
}

.scan-pin {
    position: absolute;
    width: 16px;
    height: 16px;
    border-radius: 999px;
    background: var(--rd-accent);
    box-shadow: 0 0 0 10px rgb(94 211 238 / 0.12), 0 0 32px rgb(94 211 238 / 0.88);
    animation: pulse 1.8s ease-in-out infinite;
}

.scan-pin.a {
    left: 44%;
    top: 47%;
}

.scan-pin.b {
    left: 58%;
    top: 66%;
    animation-delay: 0.4s;
}

.dataset-gallery {
    position: relative;
    min-height: 430px;
    margin: 34px 0 30px;
    padding: 26px;
    border: 1px solid rgb(255 255 255 / 0.11);
    border-radius: 22px;
    overflow: hidden;
    background:
        radial-gradient(circle at 50% 18%, rgb(94 211 238 / 0.16), transparent 28rem),
        linear-gradient(135deg, rgb(255 255 255 / 0.065), rgb(255 255 255 / 0.02)),
        rgb(8 15 28 / 0.56);
    box-shadow:
        0 1px 0 rgb(255 255 255 / 0.07) inset,
        0 28px 90px rgb(0 0 0 / 0.26);
    outline: none;
    opacity: 0;
    transform: translate3d(0, 34px, 0) scale(0.985);
    transition:
        opacity 520ms cubic-bezier(.16, 1, .3, 1),
        transform 520ms cubic-bezier(.16, 1, .3, 1),
        border-color 200ms ease,
        box-shadow 200ms ease;
}

.dataset-gallery.is-visible {
    opacity: 1;
    transform: translate3d(0, 0, 0) scale(1);
}

.dataset-gallery:focus-visible {
    outline: 2px solid rgb(94 211 238 / 0.74);
    outline-offset: 3px;
}

.gallery-copy {
    position: relative;
    z-index: 3;
    max-width: 520px;
    pointer-events: none;
}

.gallery-copy h2 {
    margin: 0 0 8px;
    font-size: 32px;
    line-height: 1.08;
}

.gallery-copy p {
    margin: 0;
    color: var(--rd-muted);
    line-height: 1.7;
}

.gallery-stage {
    position: absolute;
    inset: 56px 22px 16px;
    perspective: 1100px;
    transform-style: preserve-3d;
    cursor: grab;
    user-select: none;
}

.dataset-gallery.is-dragging .gallery-stage,
.dataset-gallery.is-dragging {
    cursor: grabbing;
}

.gallery-rail {
    position: absolute;
    left: 6%;
    right: 6%;
    bottom: 24px;
    height: 54%;
    border-radius: 42% 42% 18px 18px;
    transform: rotateX(62deg);
    transform-origin: bottom;
    background:
        linear-gradient(90deg, transparent 49%, rgb(255 255 255 / 0.18) 50%, transparent 51%),
        repeating-linear-gradient(90deg, rgb(94 211 238 / 0.12) 0 1px, transparent 1px 56px),
        repeating-linear-gradient(0deg, rgb(94 211 238 / 0.10) 0 1px, transparent 1px 40px),
        linear-gradient(180deg, rgb(30 48 72 / 0.70), rgb(10 16 28 / 0.92));
    box-shadow: 0 -18px 80px rgb(94 211 238 / 0.15);
}

.gallery-rail::after {
    content: "";
    position: absolute;
    left: 10%;
    right: 10%;
    top: 46%;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, transparent, rgb(94 211 238 / 0.82), transparent);
    filter: blur(0.3px);
}

.gallery-card {
    position: absolute;
    left: 50%;
    top: 54%;
    width: clamp(168px, 18vw, 260px);
    margin: 0;
    border-radius: 14px;
    overflow: hidden;
    border: 1px solid rgb(255 255 255 / 0.16);
    background: rgb(8 15 28 / 0.82);
    box-shadow:
        0 22px 64px rgb(0 0 0 / 0.36),
        0 0 0 1px rgb(94 211 238 / 0.10) inset;
    transform-style: preserve-3d;
    will-change: transform, opacity;
    transition: border-color 180ms ease, box-shadow 180ms ease, filter 180ms ease;
}

.gallery-card.is-center {
    border-color: rgb(94 211 238 / 0.42);
    box-shadow:
        0 28px 76px rgb(0 0 0 / 0.42),
        0 0 44px rgb(94 211 238 / 0.16),
        0 0 0 1px rgb(94 211 238 / 0.18) inset;
}

.gallery-card img {
    display: block;
    width: 100%;
    aspect-ratio: 16 / 10;
    object-fit: cover;
    filter: saturate(1.08) contrast(1.04);
    pointer-events: none;
}

.gallery-card figcaption {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    padding: 10px 12px;
    color: var(--rd-muted);
    background: rgb(7 13 24 / 0.82);
}

.gallery-card figcaption span {
    font-size: 12px;
    color: var(--rd-soft);
}

.gallery-card figcaption strong {
    min-width: 0;
    overflow: hidden;
    color: var(--rd-ink);
    font-size: 13px;
    text-overflow: ellipsis;
    white-space: nowrap;
}

.feature-swap {
    position: relative;
    display: inline-grid;
    grid-template-columns: 420px 620px;
    gap: clamp(104px, 7vw, 132px);
    align-items: center;
    width: auto;
    max-width: 100%;
    min-height: 520px;
    margin: 88px auto 0;
    left: 50%;
    transform: translateX(-50%);
}

.feature-swap-copy {
    max-width: 420px;
}

.feature-swap-copy h2 {
    margin: 0 0 12px;
    font-size: 42px;
    line-height: 1.05;
}

.feature-swap-copy p {
    margin: 0;
    color: var(--rd-muted);
    line-height: 1.7;
}

.feature-swap-copy button {
    margin-top: 24px;
    padding: 10px 16px;
    border: 1px solid rgb(94 211 238 / 0.28);
    border-radius: 999px;
    background: rgb(94 211 238 / 0.08);
    color: var(--rd-ink);
    font-family: inherit;
    cursor: pointer;
}

.swap-stack {
    position: relative;
    width: 620px;
    min-height: 430px;
    perspective: 1100px;
}

.swap-card {
    --swap-lift: 0px;
    position: absolute;
    left: 0;
    top: 0;
    width: min(620px, 100%);
    height: 330px;
    padding: 28px;
    color: var(--rd-ink);
    text-decoration: none;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
    transform:
        translate3d(calc(var(--swap-offset, 0) * -34px), calc(var(--swap-offset, 0) * 48px + var(--swap-lift)), calc(var(--swap-offset, 0) * -80px))
        rotateX(calc(var(--swap-offset, 0) * -2deg))
        rotateY(calc(var(--swap-offset, 0) * 5deg));
    opacity: calc(1 - min(var(--swap-offset, 0), 3) * 0.17);
    z-index: calc(20 - var(--swap-offset, 0));
    transition:
        transform 620ms cubic-bezier(.16, 1, .3, 1),
        opacity 420ms ease,
        border-color 200ms ease,
        box-shadow 200ms ease;
}

.swap-card.is-visible,
.swap-card.is-pressing {
    opacity: calc(1 - min(var(--swap-offset, 0), 3) * 0.17);
    transform:
        translate3d(calc(var(--swap-offset, 0) * -34px), calc(var(--swap-offset, 0) * 48px + var(--swap-lift)), calc(var(--swap-offset, 0) * -80px))
        rotateX(calc(var(--swap-offset, 0) * -2deg))
        rotateY(calc(var(--swap-offset, 0) * 5deg));
}

.swap-card.is-active {
    border-color: rgb(94 211 238 / 0.34);
    box-shadow:
        0 30px 90px rgb(0 0 0 / 0.42),
        0 0 0 1px rgb(94 211 238 / 0.18) inset,
        0 0 58px rgb(94 211 238 / 0.10);
}

.swap-card:hover {
    --swap-lift: -8px;
    transform:
        translate3d(calc(var(--swap-offset, 0) * -34px), calc(var(--swap-offset, 0) * 48px + var(--swap-lift)), calc(var(--swap-offset, 0) * -80px))
        rotateX(calc(var(--swap-offset, 0) * -2deg))
        rotateY(calc(var(--swap-offset, 0) * 5deg));
}

.swap-card-image {
    position: absolute !important;
    inset: 0;
    z-index: 0 !important;
    width: 100%;
    height: 100%;
    object-fit: cover;
    opacity: 0.34;
    filter: saturate(0.92) contrast(1.12) brightness(0.82);
    transform: scale(1.04);
    transition: opacity 260ms ease, transform 620ms cubic-bezier(.16, 1, .3, 1), filter 260ms ease;
}

.swap-card::before {
    z-index: 1;
}

.swap-card::after {
    z-index: 2;
}

.swap-card > span,
.swap-card > strong,
.swap-card > p,
.swap-card > em {
    position: relative;
    z-index: 3;
}

.swap-card:hover .swap-card-image,
.swap-card.is-active .swap-card-image {
    opacity: 0.46;
    filter: saturate(1.04) contrast(1.16) brightness(0.90);
    transform: scale(1.08);
}

.swap-card span {
    width: fit-content;
    padding: 8px 11px;
    border-radius: 999px;
    color: var(--rd-accent);
    background: rgb(94 211 238 / 0.10);
    font-size: 13px;
    font-weight: 760;
}

.swap-card strong {
    display: block;
    margin-top: auto;
    font-size: 34px;
    line-height: 1.08;
}

.swap-card p {
    max-width: 34ch;
    margin: 14px 0 0;
    color: var(--rd-muted);
    line-height: 1.65;
}

.swap-card em {
    margin-top: 26px;
    color: var(--rd-accent);
    font-style: normal;
    font-weight: 780;
}

.feature-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    margin-top: 30px;
}

.feature-tile {
    min-height: 178px;
    padding: 22px;
    color: var(--rd-ink);
    text-decoration: none;
    display: flex;
    flex-direction: column;
    justify-content: space-between;
}

.feature-tile strong {
    display: block;
    margin: 0;
    font-size: 24px;
}

.feature-tile p {
    margin: 0;
    color: var(--rd-muted);
    line-height: 1.6;
}

.feature-action {
    margin-top: 22px;
    color: var(--rd-accent);
    font-weight: 760;
    font-size: 14px;
}

.feature-index {
    display: inline-grid;
    place-items: center;
    width: 34px;
    height: 34px;
    border-radius: 10px;
    background: rgb(94 211 238 / 0.12);
    color: var(--rd-accent);
    font-weight: 760;
}

.page-hero {
    position: relative;
    overflow: hidden;
    display: grid;
    grid-template-columns: minmax(0, 0.9fr) minmax(260px, 0.34fr);
    gap: 22px;
    align-items: end;
    margin: 18px 0 18px;
    padding: 28px;
    border-radius: 22px;
    border: 1px solid rgb(255 255 255 / 0.11);
    background:
        radial-gradient(circle at 75% 20%, rgb(94 211 238 / 0.16), transparent 24rem),
        linear-gradient(135deg, rgb(255 255 255 / 0.075), rgb(255 255 255 / 0.025));
}

.route-shell .page-hero {
    min-height: 220px;
    margin: 14px 0 20px;
    border-radius: 18px;
}

.page-hero h1 {
    margin: 8px 0 10px;
    font-size: clamp(38px, 4.8vw, 72px);
    line-height: 1.03;
    letter-spacing: -0.025em;
}

.page-hero p {
    margin: 0;
    max-width: 72ch;
    color: var(--rd-muted);
    line-height: 1.7;
}

.page-visual {
    position: relative;
    min-height: 170px;
    border-radius: 18px;
    border: 1px solid rgb(255 255 255 / 0.10);
    background:
        repeating-linear-gradient(90deg, rgb(94 211 238 / 0.12) 0 1px, transparent 1px 38px),
        repeating-linear-gradient(0deg, rgb(94 211 238 / 0.10) 0 1px, transparent 1px 34px),
        linear-gradient(135deg, rgb(94 211 238 / 0.10), rgb(74 113 255 / 0.10));
    transform: perspective(600px) rotateX(58deg) rotateZ(-7deg);
    transform-origin: center;
    box-shadow: 0 28px 70px rgb(0 0 0 / 0.30);
}

.page-visual::before,
.page-visual::after {
    content: "";
    position: absolute;
    border-radius: 999px;
}

.page-visual::before {
    width: 90px;
    height: 90px;
    left: 26%;
    top: 32%;
    background: radial-gradient(circle, rgb(94 211 238 / 0.42), transparent 62%);
    animation: pulse 2.4s ease-in-out infinite;
}

.page-visual::after {
    left: 8%;
    right: 8%;
    top: 48%;
    height: 8px;
    background: linear-gradient(90deg, transparent, rgb(94 211 238 / 0.90), transparent);
    animation: scanX 3.1s ease-in-out infinite;
}

.orbit-sample {
    position: absolute;
    inset: 0;
    transform: translateZ(22px);
    transform-style: preserve-3d;
}

.orbit-track {
    position: absolute;
    inset: 24px 18px;
    border: 1px solid rgb(94 211 238 / 0.22);
    border-radius: 999px;
    box-shadow:
        0 0 36px rgb(94 211 238 / 0.10),
        0 0 0 1px rgb(255 255 255 / 0.05) inset;
}

.orbit-core {
    position: absolute;
    left: 50%;
    top: 54%;
    width: 54px;
    height: 54px;
    border-radius: 999px;
    transform: translate(-50%, -50%);
    background: radial-gradient(circle, rgb(94 211 238 / 0.38), transparent 66%);
    filter: blur(0.2px);
}

.orbit-thumb {
    position: absolute;
    left: 0;
    top: 0;
    width: 74px;
    height: 52px;
    border-radius: 9px;
    object-fit: cover;
    border: 1px solid rgb(255 255 255 / 0.28);
    box-shadow:
        0 14px 30px rgb(0 0 0 / 0.30),
        0 0 24px rgb(94 211 238 / 0.12);
    offset-path: ellipse(39% 25% at 50% 54%);
    offset-rotate: 0deg;
    offset-distance: var(--orbit-start);
    animation: orbitTravel 26s linear infinite;
    animation-delay: calc(var(--orbit-i) * -5.2s);
    filter: saturate(1.12) brightness(1.06);
}

.page-visual:hover .orbit-thumb {
    animation-play-state: paused;
}

.status-chip {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    padding: 9px 12px;
    border-radius: 999px;
    border: 1px solid rgb(255 255 255 / 0.12);
    color: var(--rd-muted);
    white-space: nowrap;
}

.status-chip::before {
    content: "";
    width: 9px;
    height: 9px;
    border-radius: 999px;
    background: var(--rd-success);
    box-shadow: 0 0 20px rgb(83 220 160 / 0.72);
}

.about-manifest {
    margin: 36px 0 22px;
    padding: 30px;
    border-radius: 22px;
    border: 1px solid rgb(255 255 255 / 0.11);
    background:
        radial-gradient(circle at 12% 0%, rgb(94 211 238 / 0.13), transparent 28rem),
        linear-gradient(135deg, rgb(255 255 255 / 0.065), rgb(255 255 255 / 0.024)),
        rgb(8 15 28 / 0.62);
    box-shadow:
        0 1px 0 rgb(255 255 255 / 0.07) inset,
        0 28px 90px rgb(0 0 0 / 0.26);
}

.scroll-reveal {
    margin: 0;
    max-width: 980px;
    transform-origin: 0% 50%;
    transform: rotate(2deg);
}

.scroll-reveal-text {
    margin: 0;
    color: var(--rd-ink);
    font-size: clamp(32px, 3.8vw, 58px);
    line-height: 1.12;
    font-weight: 820;
    letter-spacing: 0;
    text-wrap: balance;
}

.scroll-reveal-text .word {
    display: inline-block;
    opacity: 0.16;
    filter: blur(5px);
    transform: translate3d(0, 0.42em, 0);
    transition:
        opacity 520ms cubic-bezier(.16, 1, .3, 1),
        filter 520ms cubic-bezier(.16, 1, .3, 1),
        transform 520ms cubic-bezier(.16, 1, .3, 1);
    transition-delay: calc(min(var(--word-i, 0), 30) * 18ms);
}

.scroll-reveal.is-visible {
    transform: rotate(0deg);
    transition: transform 720ms cubic-bezier(.16, 1, .3, 1);
}

.scroll-reveal.is-visible .word {
    opacity: 1;
    filter: blur(0);
    transform: translate3d(0, 0, 0);
}

@supports (animation-timeline: view()) {
    .scroll-reveal {
        animation: scrollRevealRotate linear both;
        animation-timeline: view();
        animation-range: entry 0% cover 42%;
    }

    .scroll-reveal-text .word {
        animation: scrollRevealWord linear both;
        animation-timeline: view();
        animation-range: entry 12% cover 46%;
        animation-delay: calc(min(var(--word-i, 0), 34) * 8ms);
    }
}

.about-grid {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 14px;
    align-items: stretch;
}

.about-card {
    min-height: 230px;
    padding: 24px;
    display: flex;
    flex-direction: column;
}

.about-card h2 {
    margin: 0 0 14px;
    color: var(--rd-ink);
    font-size: 24px;
    line-height: 1.16;
    letter-spacing: 0;
    text-wrap: balance;
}

.about-card p {
    margin: auto 0 0;
    color: var(--rd-muted);
    font-size: 14px;
    line-height: 1.7;
    text-wrap: pretty;
}

.workspace {
    display: grid;
    grid-template-columns: clamp(300px, 20vw, 360px) minmax(620px, 1fr);
    gap: 20px;
    align-items: stretch;
    width: 100%;
}

.route-workspace {
    grid-template-areas: "controls results";
    align-items: stretch;
}

.route-workspace > .control-card {
    grid-area: controls;
}

.route-workspace > .result-stack {
    grid-area: results;
}

.route-workspace > .control-card,
.route-workspace > .result-stack > .result-card {
    height: 100%;
}

.control-card,
.result-card,
.ai-card {
    padding: 20px;
}

.control-card {
    position: sticky;
    top: 116px;
}

.route-workspace > .control-card > .gap {
    min-height: 100%;
}

.control-card h2,
.result-card h2,
.ai-card h2 {
    margin: 0 0 8px;
    font-size: 19px;
}

.control-card p,
.result-card p,
.ai-card p {
    color: var(--rd-muted);
}

.control-card > .gap,
.result-card > .gap,
.ai-card > .gap {
    gap: 14px !important;
}

.control-card > .styler,
.result-card > .styler,
.ai-card > .styler {
    padding: 0 !important;
    border: 0 !important;
    background: transparent !important;
    box-shadow: none !important;
}

.control-card .block,
.result-card .block,
.ai-card .block,
.control-card .form,
.result-card .form,
.ai-card .form {
    border-radius: 12px !important;
    border-color: rgb(255 255 255 / 0.055) !important;
    background: rgb(8 15 28 / 0.18) !important;
    box-shadow: none !important;
}

.control-card .block:has(.html-container),
.result-card .block:has(.html-container),
.ai-card .block:has(.html-container) {
    padding: 0 !important;
    border-color: transparent !important;
    background: transparent !important;
}

.control-card label,
.result-card label,
.ai-card label,
.control-card .label-wrap,
.result-card .label-wrap,
.ai-card .label-wrap {
    color: var(--rd-muted) !important;
    font-weight: 620 !important;
}

.control-card input,
.control-card textarea,
.result-card input,
.result-card textarea,
.ai-card input,
.ai-card textarea {
    color: var(--rd-ink) !important;
    background: rgb(7 13 24 / 0.64) !important;
}

.result-stack {
    display: grid;
    gap: 18px;
    min-width: 0;
}

.advice-stack {
    display: block;
    gap: 18px;
    position: fixed;
    right: 24px;
    top: 118px;
    width: min(390px, calc(100vw - 48px));
    max-height: calc(100dvh - 148px);
    overflow: hidden;
    z-index: 70;
    transform: translateX(calc(100% + 36px));
    opacity: 0;
    pointer-events: none;
    padding: 18px;
    border: 1px solid rgb(255 255 255 / 0.12);
    border-radius: 18px;
    background:
        radial-gradient(circle at 14% 0%, rgb(94 211 238 / 0.13), transparent 18rem),
        linear-gradient(180deg, rgb(255 255 255 / 0.065), rgb(255 255 255 / 0.026)),
        rgb(11 19 33 / 0.94);
    box-shadow:
        0 1px 0 rgb(255 255 255 / 0.08) inset,
        0 24px 78px rgb(0 0 0 / 0.38);
    backdrop-filter: blur(18px);
    transition: transform 260ms cubic-bezier(.16, 1, .3, 1), opacity 200ms ease;
}

.advice-stack,
.advice-stack * {
    scrollbar-width: none !important;
    -ms-overflow-style: none !important;
}

.advice-stack::-webkit-scrollbar,
.advice-stack *::-webkit-scrollbar {
    display: none !important;
    width: 0 !important;
    height: 0 !important;
}

body.ai-open .advice-stack,
body.ai-open .gradio-container .advice-stack {
    transform: translateX(0) !important;
    opacity: 1 !important;
    pointer-events: auto !important;
}

.advice-dock-head {
    display: none !important;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    margin-bottom: 12px;
    padding: 12px 14px;
    border: 1px solid rgb(255 255 255 / 0.11);
    border-radius: var(--rd-radius);
    background:
        linear-gradient(135deg, rgb(94 211 238 / 0.11), transparent 46%),
        rgb(8 15 28 / 0.88);
    box-shadow:
        0 1px 0 rgb(255 255 255 / 0.08) inset,
        0 16px 44px rgb(0 0 0 / 0.22);
}

.advice-dock-head strong {
    color: var(--rd-ink);
    font-size: 15px;
}

.advice-dock-close {
    display: none !important;
    width: 32px !important;
    height: 32px !important;
    min-width: 32px !important;
    padding: 0 !important;
    border-radius: 999px !important;
    border: 1px solid rgb(255 255 255 / 0.13) !important;
    background: rgb(255 255 255 / 0.06) !important;
    color: var(--rd-ink) !important;
    font-size: 20px !important;
    line-height: 1 !important;
    cursor: pointer !important;
}

.advice-dock-close:hover {
    border-color: rgb(94 211 238 / 0.34) !important;
    background: rgb(94 211 238 / 0.12) !important;
}

.advice-stack .ai-card {
    padding: 0;
    border: 0;
    border-radius: 0;
    background: transparent;
    box-shadow: none;
    overflow: visible;
    opacity: 1;
    transform: none;
}

.ai-dock-tabs {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 8px;
    margin-bottom: 12px;
    padding: 5px;
    border: 1px solid rgb(255 255 255 / 0.10);
    border-radius: 999px;
    background: rgb(8 15 28 / 0.72);
}

.ai-dock-tabs button {
    min-width: 0 !important;
    min-height: 34px !important;
    padding: 7px 8px !important;
    border: 0 !important;
    border-radius: 999px !important;
    background: transparent !important;
    color: var(--rd-muted) !important;
    font: inherit !important;
    font-size: 12px !important;
    font-weight: 760 !important;
    cursor: pointer !important;
}

.ai-dock-tabs button.is-active {
    background: linear-gradient(135deg, rgb(94 211 238 / 0.22), rgb(118 239 214 / 0.16)) !important;
    color: var(--rd-ink) !important;
    box-shadow: 0 0 0 1px rgb(94 211 238 / 0.20) inset;
}

.ai-chat-pane {
    display: none !important;
}

.advice-stack.chat-mode .ai-advice-pane {
    display: none !important;
}

.advice-stack.chat-mode .ai-chat-pane {
    display: flex !important;
}

.ai-chat-pane > .gap {
    gap: 10px !important;
}

.ai-chat-note {
    margin: 0 0 2px;
    color: var(--rd-muted);
    font-size: 13px;
    line-height: 1.6;
}

.ai-chat-answer {
    min-height: 132px;
    padding: 14px;
    border: 1px solid rgb(255 255 255 / 0.11);
    border-radius: 16px;
    background: rgb(8 15 28 / 0.64);
    color: var(--rd-ink);
}

.ai-chat-answer p {
    margin: 0 0 10px;
    line-height: 1.65;
}

.ai-chat-answer p:last-child {
    margin-bottom: 0;
}

.advice-stack .ai-card::before,
.advice-stack .ai-card::after,
.advice-stack .ai-card > .border-glow-layer,
.advice-stack .ai-card > .pixel-canvas {
    display: none !important;
}

.ai-fab {
    pointer-events: auto;
    right: 26px;
    bottom: 26px;
    z-index: 80;
    width: 58px;
    height: 58px;
    border-radius: 999px;
    border: 1px solid rgb(94 211 238 / 0.36);
    background:
        radial-gradient(circle at 32% 18%, rgb(255 255 255 / 0.22), transparent 34%),
        linear-gradient(135deg, var(--rd-primary), var(--rd-accent));
    color: oklch(0.12 0.03 257);
    font-weight: 900;
    box-shadow:
        0 18px 54px rgb(44 164 214 / 0.34),
        0 0 0 8px rgb(94 211 238 / 0.07);
    cursor: grab;
    touch-action: none;
    user-select: none;
    transition: transform 180ms ease, box-shadow 180ms ease, filter 180ms ease;
}

.ai-fab span {
    display: grid;
    place-items: center;
}

.ai-fab:hover {
    transform: translateY(-3px) scale(1.04);
    filter: brightness(1.06);
}

.ai-fab.is-dragging {
    cursor: grabbing;
    transform: scale(1.05);
    filter: brightness(1.08);
}

body.ai-busy .ai-fab:not(.has-update) {
    filter: saturate(0.82);
    box-shadow:
        0 14px 42px rgb(44 164 214 / 0.24),
        0 0 0 7px rgb(94 211 238 / 0.045);
}

.ai-fab.has-update,
body.ai-ready .ai-fab {
    animation: aiNotify 1.1s ease-in-out infinite;
}

.metric-row {
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 10px;
    margin-bottom: 12px;
}

.metric {
    padding: 12px;
    border-radius: 12px;
    background:
        linear-gradient(145deg, rgb(94 211 238 / 0.075), transparent 42%),
        rgb(255 255 255 / 0.055);
    border: 1px solid rgb(255 255 255 / 0.08);
    min-width: 0;
    transform: translateZ(18px);
    transition: transform 180ms ease, border-color 180ms ease, background 180ms ease;
}

.metric:hover,
.advice-item:hover {
    border-color: rgb(94 211 238 / 0.28);
    transform: translateZ(28px) translateY(-2px);
}

.metric strong {
    display: block;
    margin-top: 4px;
    font-size: 20px;
    word-break: break-word;
}

.advice-grid {
    display: grid;
    grid-template-columns: 1fr;
    gap: 12px;
}

.advice-item {
    position: relative;
    overflow: hidden;
    padding: 13px;
    border-radius: 12px;
    border: 1px solid rgb(255 255 255 / 0.09);
    background:
        linear-gradient(135deg, rgb(94 211 238 / 0.065), transparent 46%),
        rgb(255 255 255 / 0.045);
    transform: translateZ(14px);
    transition: transform 180ms ease, border-color 180ms ease, background 180ms ease;
}

.advice-item::after {
    content: "";
    position: absolute;
    inset: auto 12px 0 12px;
    height: 1px;
    background: linear-gradient(90deg, transparent, rgb(94 211 238 / 0.45), transparent);
    opacity: 0.8;
}

.advice-item span {
    display: block;
    color: var(--rd-soft);
    font-size: 12px;
    margin-bottom: 5px;
}

.advice-item strong {
    display: block;
    color: var(--rd-ink);
    line-height: 1.5;
}

.empty-state {
    min-height: 188px;
    display: grid;
    place-content: center;
    text-align: center;
    gap: 8px;
    border: 1px dashed rgb(255 255 255 / 0.16);
    border-radius: var(--rd-radius);
    color: var(--rd-muted);
    background:
        linear-gradient(135deg, rgb(94 211 238 / 0.07), transparent),
        rgb(255 255 255 / 0.035);
}

.empty-state strong {
    color: var(--rd-ink);
    font-size: 20px;
}

.result-media img,
.result-media video,
.gradio-gallery {
    border-radius: var(--rd-radius-sm) !important;
}

.gradio-gallery,
.result-media,
video,
img {
    background:
        repeating-linear-gradient(90deg, rgb(94 211 238 / 0.055) 0 1px, transparent 1px 34px),
        repeating-linear-gradient(0deg, rgb(94 211 238 / 0.045) 0 1px, transparent 1px 34px),
        rgb(5 10 20 / 0.76) !important;
}

.empty,
.empty-wrapper,
.unpadded_box {
    background-color: rgb(5 10 20 / 0.56) !important;
    color: var(--rd-muted) !important;
}

table {
    color: var(--rd-ink) !important;
}

thead,
tbody,
tr,
td,
th {
    border-color: rgb(255 255 255 / 0.10) !important;
}

.compact-json {
    max-height: 360px;
    overflow: auto;
}

.control-card .label-wrap,
.result-card .label-wrap,
.ai-card .label-wrap,
.control-card label[data-testid="block-label"],
.result-card label[data-testid="block-label"],
.ai-card label[data-testid="block-label"] {
    display: none !important;
}

.gr-button-primary,
button.primary {
    position: relative !important;
    overflow: hidden !important;
    border-radius: 999px !important;
    font-weight: 760 !important;
    background: linear-gradient(135deg, var(--rd-primary), var(--rd-accent)) !important;
    color: oklch(0.12 0.03 257) !important;
    border: 0 !important;
    box-shadow: 0 16px 38px rgb(44 164 214 / 0.28) !important;
    transition: transform 160ms ease, filter 160ms ease !important;
}

.gr-button-primary:hover,
button.primary:hover {
    filter: brightness(1.05);
    transform: translateY(-1px);
}

input,
textarea,
.wrap,
.block,
.form {
    border-color: rgb(255 255 255 / 0.12) !important;
}

input:focus,
textarea:focus,
button:focus-visible,
a:focus-visible {
    outline: 2px solid rgb(94 211 238 / 0.74) !important;
    outline-offset: 2px !important;
}

.interaction-ripple {
    position: absolute;
    width: 12px;
    height: 12px;
    border-radius: 999px;
    pointer-events: none;
    background: rgb(94 211 238 / 0.34);
    box-shadow: 0 0 34px rgb(94 211 238 / 0.38);
    transform: translate(-50%, -50%) scale(0);
    animation: rippleOut 620ms cubic-bezier(.16, 1, .3, 1) forwards;
    z-index: 3;
}

.is-pressing {
    transform: translateY(1px) scale(0.996);
}

@keyframes scanY {
    0%, 100% { transform: translateY(0); opacity: 0.55; }
    50% { transform: translateY(280px); opacity: 1; }
}

@keyframes pulse {
    0%, 100% { transform: scale(0.92); opacity: 0.7; }
    50% { transform: scale(1.08); opacity: 1; }
}

@keyframes scanX {
    0%, 100% { transform: translateX(-16%); opacity: 0.48; }
    50% { transform: translateX(16%); opacity: 1; }
}

@keyframes depthScan {
    0%, 100% { transform: translate3d(-18px, -4px, 0) rotateZ(-8deg); opacity: 0.36; }
    50% { transform: translate3d(18px, 12px, 0) rotateZ(-8deg); opacity: 0.92; }
}

@keyframes railSweep {
    0%, 100% { transform: translateX(-45%); }
    50% { transform: translateX(45%); }
}

@keyframes orbitTravel {
    to { offset-distance: calc(var(--orbit-start) + 100%); }
}

@keyframes rippleOut {
    to {
        opacity: 0;
        transform: translate(-50%, -50%) scale(24);
    }
}

@keyframes backgroundBurst {
    0% {
        opacity: 0.9;
        transform: translate(-50%, -50%) scale(0);
    }
    100% {
        opacity: 0;
        transform: translate(-50%, -50%) scale(34);
    }
}

@keyframes aiNotify {
    0%, 100% {
        transform: translateY(0) scale(1);
        box-shadow:
            0 18px 54px rgb(44 164 214 / 0.34),
            0 0 0 8px rgb(94 211 238 / 0.07);
    }
    50% {
        transform: translateY(-4px) scale(1.08);
        box-shadow:
            0 24px 70px rgb(44 164 214 / 0.46),
            0 0 0 16px rgb(94 211 238 / 0.12);
    }
}

@keyframes scrollProgress {
    from { transform: scaleX(0); }
    to { transform: scaleX(1); }
}

@keyframes scrollRevealRotate {
    from { transform: rotate(2deg); }
    to { transform: rotate(0deg); }
}

@keyframes scrollRevealWord {
    from {
        opacity: 0.16;
        filter: blur(5px);
        transform: translate3d(0, 0.42em, 0);
    }
    to {
        opacity: 1;
        filter: blur(0);
        transform: translate3d(0, 0, 0);
    }
}

@supports not (animation-timeline: scroll()) {
    .scroll-progress {
        transform: scaleX(1);
        opacity: 0.22;
    }
}

@media (max-width: 1180px) {
    .feature-swap {
        grid-template-columns: 360px 460px;
        gap: 64px;
    }

    .feature-swap-copy {
        max-width: 360px;
    }

    .swap-card {
        width: min(460px, 100%);
    }

    .swap-stack {
        width: 460px;
    }

    .workspace {
        grid-template-columns: minmax(300px, 360px) minmax(0, 1fr);
    }

    .route-workspace {
        grid-template-areas: "controls results";
    }

    .metric-row {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }

    .about-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

@media (max-width: 980px) {
    .route-workspace {
        grid-template-areas:
            "controls"
            "results";
        grid-template-columns: 1fr;
    }

    .control-card {
        position: static;
        height: auto;
    }

    .app-shell {
        padding: 16px;
    }

    .top-nav,
    .page-hero {
        align-items: flex-start;
        flex-direction: column;
    }

    .hero,
    .workspace,
    .page-hero {
        grid-template-columns: 1fr;
    }

    .app-shell {
        width: min(100% - 28px, 1480px) !important;
        padding-top: 14px;
    }

    .scanner-scene {
        min-height: 340px;
    }

    .hero {
        gap: 24px;
        min-height: auto;
    }

    .dataset-gallery {
        min-height: 390px;
        padding: 20px;
    }

    .gallery-stage {
        inset: 92px 10px 14px;
    }

    .gallery-card {
        width: clamp(142px, 46vw, 210px);
    }

    .feature-swap {
        display: grid;
        grid-template-columns: 1fr;
        gap: 22px;
        width: 100%;
        min-height: auto;
        margin-top: 96px;
        left: auto;
        transform: none;
    }

    .feature-swap-copy {
        max-width: 680px;
    }

    .swap-stack {
        width: 100%;
        min-height: 0;
        display: grid;
        grid-template-columns: repeat(2, minmax(0, 1fr));
        gap: 14px;
        perspective: none;
    }

    .swap-card,
    .swap-card.is-visible,
    .swap-card.is-pressing,
    .swap-card:hover {
        position: relative;
        inset: auto;
        width: 100%;
        height: auto;
        min-height: 260px;
        transform: none;
        opacity: 1;
        z-index: auto;
    }

    .feature-grid,
    .metric-row,
    .advice-grid,
    .hero-grid {
        grid-template-columns: 1fr;
    }

    .control-card {
        position: static;
    }

    .route-workspace > .control-card,
    .route-workspace > .result-stack > .result-card {
        height: auto;
    }

    .route-workspace > .control-card > .gap {
        min-height: 0;
    }

}

@media (max-width: 620px) {
    .cursor-glow,
    .cursor-dot,
    .cursor-trail {
        display: none;
    }

    .nav-links {
        width: 100%;
        justify-content: flex-start;
    }

    .nav-links a,
    .nav-links button,
    .cta-row a {
        padding: 9px 11px;
        font-size: 13px;
    }

    .scroll-reveal-text {
        font-size: 32px;
    }

    .about-manifest {
        padding: 20px;
    }

    .about-grid,
    .swap-stack {
        grid-template-columns: 1fr;
    }

    .about-card {
        min-height: 200px;
    }

    .hero h1,
    .page-hero h1 {
        font-size: 38px;
        line-height: 1.04;
        max-width: 100%;
    }

    .page-hero,
    .control-card,
    .result-card,
    .ai-card {
        padding: 16px;
    }

    .ai-fab {
        right: 18px;
        bottom: 18px;
    }

    .advice-stack {
        right: 14px;
        top: 84px;
        width: calc(100vw - 28px);
        max-height: calc(100dvh - 108px);
    }

    .metric-row {
        grid-template-columns: 1fr;
    }
}

@media (prefers-reduced-motion: reduce) {
    *,
    *::before,
    *::after {
        animation-duration: 0.01ms !important;
        animation-iteration-count: 1 !important;
        scroll-behavior: auto !important;
        transition-duration: 0.01ms !important;
    }

    .cursor-glow,
    .cursor-dot,
    .cursor-trail {
        display: none;
    }

    .split-parent .split-char {
        opacity: 1;
        transform: none;
        filter: none;
        transition: none;
    }

    .orbit-thumb {
        animation: none !important;
    }
}

@media (pointer: coarse) {
    .cursor-glow,
    .cursor-dot,
    .cursor-trail {
        display: none;
    }
}
"""

APP_THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.cyan,
    secondary_hue=gr.themes.colors.blue,
    neutral_hue=gr.themes.colors.slate,
).set(
    body_background_fill="oklch(0.115 0.025 257)",
    body_text_color="oklch(0.955 0.012 245)",
    block_background_fill="oklch(0.205 0.034 257)",
    block_border_color="oklch(0.36 0.045 252)",
    button_primary_background_fill="oklch(0.70 0.14 217)",
    button_primary_background_fill_hover="oklch(0.76 0.13 188)",
    button_primary_text_color="oklch(0.12 0.03 257)",
    input_background_fill="oklch(0.155 0.035 257)",
)


def init_models():
    global detector, enhancer, video_processor, tracker

    if detector is None:
        detector = RoadDamageDetector(model_path=best_model_path)

    if enhancer is None:
        device = 'cuda' if cv2.cuda.getCudaEnabledDeviceCount() > 0 else 'cpu'
        enhancer = get_iat_enhancer('exposure', device=device)

    if tracker is None:
        tracker = DefectTracker()

    if video_processor is None:
        video_processor = VideoProcessor(detector, enhancer, tracker)


def _glm_api_key():
    return (
        os.environ.get("ZHIPUAI_API_KEY")
        or os.environ.get("BIGMODEL_API_KEY")
        or os.environ.get("GLM_API_KEY")
    )


def _advice_signature(report, mode):
    compact = {
        "mode": mode,
        "total": report.get("总缺陷数"),
        "class_stats": report.get("按类别统计"),
        "severity_stats": report.get("严重程度分布"),
        "risk": report.get("风险评估"),
        "batch_total": report.get("总图片数"),
        "batch_success": report.get("成功检测"),
        "batch_failed": report.get("失败"),
        "batch_details": [
            {
                "缺陷数": item.get("缺陷数", 0),
                "风险评估": item.get("风险评估"),
            }
            for item in report.get("详情", [])[:12]
        ],
        "video": report.get("检测结果"),
    }
    return json.dumps(compact, ensure_ascii=False, sort_keys=True, default=str)


def _fallback_advice(report, mode):
    if mode == "batch":
        total = sum(item.get("缺陷数", 0) for item in report.get("详情", []))
        failed = report.get("失败", 0)
        if total:
            return {
                "风险评估": f"本批次累计识别 {total} 个缺陷，建议优先复核缺陷数量较高的样本。",
                "处置时效": "按样本风险排序进入人工复核，高风险样本优先。",
                "修复方案": "先核对输出图库与原始图像，再按裂缝、坑洞类型分别归档。",
                "巡检建议": f"{failed} 个文件未完成处理；建议检查文件格式、路径和图像完整性。" if failed else "抽查无缺陷样本，确认模型在良好路况下的稳定性。",
            }
        return {
            "风险评估": "本批次未识别到裂缝或坑洞，整体呈低风险状态。",
            "处置时效": "无需维修处置，建议保留批量检测记录作为数据集基线。",
            "修复方案": "不安排修补作业；继续扩充不同光照、雨后和重载路段样本。",
            "巡检建议": "建议抽样复核少量原图，确认无缺陷判断与人工目视结果一致。",
        }

    if mode == "video":
        result = report.get("检测结果", {})
        total = result.get("总缺陷数", 0)
        if total:
            return {
                "风险评估": f"视频中累计识别 {total} 个缺陷，存在连续路段风险，需要结合关键帧复核。",
                "处置时效": "建议在导出视频完成后优先复核缺陷密集片段。",
                "修复方案": "按关键帧定位缺陷路段，结合现场桩号或 GPS 信息形成维修清单。",
                "巡检建议": "复核连续帧中的重复目标，避免同一缺陷被多次计入。",
            }
        return {
            "风险评估": "视频未识别到裂缝或坑洞，当前检测片段整体低风险。",
            "处置时效": "无需维修处置，可纳入常规巡检归档。",
            "修复方案": "保持现状；保留视频结果作为该路段良好通行状态记录。",
            "巡检建议": "建议在雨后、夜间或车流高峰条件下补充一次视频样本复检。",
        }

    return {
        "风险评估": report.get("风险评估"),
        "处置时效": report.get("处置时效"),
        "修复方案": report.get("修复方案"),
        "巡检建议": report.get("巡检建议"),
    }


def _parse_glm_json(content):
    text = str(content or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        text = text[start:end + 1]
    return json.loads(text)


def _normalize_advice(data, fallback):
    normalized = {}
    for key in ("风险评估", "处置时效", "修复方案", "巡检建议"):
        value = data.get(key) if isinstance(data, dict) else None
        if isinstance(value, (list, tuple)):
            value = "；".join(str(item).strip() for item in value if str(item).strip())
        value = str(value or "").strip()
        normalized[key] = value or fallback.get(key) or "无"
    return normalized


def _online_error_text(exc):
    if isinstance(exc, urllib.error.HTTPError):
        try:
            payload = exc.read().decode("utf-8", "replace")
            data = json.loads(payload)
            message = data.get("error", {}).get("message") or payload
        except Exception:
            message = str(exc)
        return f"HTTP {exc.code}: {message}"
    return exc.__class__.__name__


def _generate_glm_advice(report, mode="image"):
    fallback = _fallback_advice(report, mode)
    api_key = _glm_api_key()
    if not api_key:
        return fallback, "local"

    signature = _advice_signature(report, mode)
    if signature in GLM_ADVICE_CACHE:
        return GLM_ADVICE_CACHE[signature], "glm-cache"

    payload_report = {
        "页面类型": mode,
        "总缺陷数": report.get("总缺陷数"),
        "按类别统计": report.get("按类别统计"),
        "严重程度分布": report.get("严重程度分布"),
        "处理耗时": report.get("处理耗时"),
        "缺陷详情": report.get("缺陷详情", [])[:8],
        "批量摘要": {
            "总图片数": report.get("总图片数"),
            "成功检测": report.get("成功检测"),
            "失败": report.get("失败"),
            "详情": report.get("详情", [])[:12],
        },
        "视频信息": report.get("视频信息"),
        "检测结果": report.get("检测结果"),
    }
    messages = [
        {
            "role": "system",
            "content": (
                "你是道路养护巡检专家。根据目标检测结果生成简洁、专业、可执行的中文处置建议。"
                "即使没有缺陷，也要给出良好路况的归档、复检和巡检建议。"
                "不要照抄输入字段，不要写泛泛而谈的套话，要结合缺陷数量、类型、严重程度或无缺陷状态重新组织建议。"
                "只返回 JSON，不要 Markdown。JSON 必须包含四个字符串字段：风险评估、处置时效、修复方案、巡检建议。"
            ),
        },
        {
            "role": "user",
            "content": json.dumps(payload_report, ensure_ascii=False, default=str),
        },
    ]
    body = json.dumps(
        {
            "model": GLM_MODEL,
            "messages": messages,
            "temperature": 0.35,
            "top_p": 0.8,
            "max_tokens": 600,
            "response_format": {"type": "json_object"},
            "thinking": {"type": "disabled"},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        GLM_API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(request, timeout=22) as response:
            result = json.loads(response.read().decode("utf-8"))
        content = result["choices"][0]["message"]["content"]
        advice = _normalize_advice(_parse_glm_json(content), fallback)
        GLM_ADVICE_CACHE[signature] = advice
        return advice, "glm"
    except (KeyError, ValueError, json.JSONDecodeError, urllib.error.URLError, TimeoutError, OSError) as exc:
        fallback["巡检建议"] = f"{fallback.get('巡检建议', '')}（模型建议暂不可用，已使用本地规则：{_online_error_text(exc)}）"
        return fallback, "local-fallback"


def _apply_ai_advice(report, mode="image"):
    if "错误" in report:
        return report
    advice, source = _generate_glm_advice(report, mode)
    report.update(advice)
    report["AI建议来源"] = source
    return report


def _report_context_text(report, mode="image"):
    if not report:
        return "暂无检测上下文。"
    context = {
        "页面类型": mode,
        "总缺陷数": report.get("总缺陷数"),
        "按类别统计": report.get("按类别统计"),
        "严重程度分布": report.get("严重程度分布"),
        "处理耗时": report.get("处理耗时"),
        "风险评估": report.get("风险评估"),
        "处置时效": report.get("处置时效"),
        "修复方案": report.get("修复方案"),
        "巡检建议": report.get("巡检建议"),
        "缺陷详情": report.get("缺陷详情", [])[:10],
        "批量摘要": {
            "总图片数": report.get("总图片数"),
            "成功检测": report.get("成功检测"),
            "失败": report.get("失败"),
            "详情": report.get("详情", [])[:12],
        },
        "视频信息": report.get("视频信息"),
        "检测结果": report.get("检测结果"),
    }
    return json.dumps(context, ensure_ascii=False, default=str)


def ask_ai_question(question, report, mode="image"):
    question = str(question or "").strip()
    if not question:
        return "请输入你想追问的问题。"
    if not report or report.get("错误"):
        return "当前还没有可用的检测上下文。请先上传图片、视频或打开摄像头完成一次检测。"

    api_key = _glm_api_key()
    if not api_key:
        return "在线模型未配置 API Key。请在启动服务前设置 ZHIPUAI_API_KEY、BIGMODEL_API_KEY 或 GLM_API_KEY。"

    messages = [
        {
            "role": "system",
            "content": (
                "你是道路缺陷检测系统中的在线分析助手。"
                "只能依据用户问题和系统提供的最近一次检测上下文回答；不要编造未检测到的信息。"
                "如果用户问图片、视频或摄像头画面，你要说明当前依据来自检测结果、缺陷统计和风险摘要，而不是直接观看原始像素。"
                "回答要专业、具体、简洁，优先给出可执行判断。"
            ),
        },
        {
            "role": "user",
            "content": (
                f"最近一次检测上下文：{_report_context_text(report, mode)}\n\n"
                f"用户问题：{question}"
            ),
        },
    ]
    body = json.dumps(
        {
            "model": GLM_MODEL,
            "messages": messages,
            "temperature": 0.55,
            "top_p": 0.85,
            "max_tokens": 900,
            "thinking": {"type": "disabled"},
        },
        ensure_ascii=False,
    ).encode("utf-8")
    request = urllib.request.Request(
        GLM_API_URL,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=24) as response:
            result = json.loads(response.read().decode("utf-8"))
        answer = str(result["choices"][0]["message"]["content"]).strip()
        return answer or "在线模型未返回有效内容，请稍后重试。"
    except (KeyError, ValueError, json.JSONDecodeError, urllib.error.URLError, TimeoutError, OSError) as exc:
        return f"在线模型暂时不可用：{_online_error_text(exc)}。当前检测建议仍可参考左侧结果。"


def _ask_image_ai(question, report):
    return ask_ai_question(question, report, "image")


def _ask_batch_ai(question, report):
    return ask_ai_question(question, report, "batch")


def _ask_video_ai(question, report):
    return ask_ai_question(question, report, "video")


def _ask_camera_ai(question, report):
    return ask_ai_question(question, report, "camera")


def _report(detections, processing_time):
    stats = generate_statistics(detections)
    repair_report = generate_repair_report(detections)
    if stats['total_defects'] == 0:
        repair_report = {
            '风险评估': '未识别到裂缝或坑洞，当前样本可判定为低风险路况；建议作为该路段的良好基线样本留存。',
            '处置时效': '无需维修处置，纳入常规巡检周期；高频通行、雨后或重载车辆通行后可安排抽样复检。',
            '修复方案': '保持现状，不安排临时封闭或修补作业；保留原图、检测结果和阈值配置，便于后续同路段对比。',
            '巡检建议': '继续关注路肩、车道边线、排水区域和轮迹带；如后续出现连续细纹、局部沉陷、积水痕迹或反复误报，再提高复核优先级。',
        }

    report = {
        '总缺陷数': stats['total_defects'],
        '按类别统计': stats['by_class_cn'],
        '严重程度分布': stats['severity_counts_cn'],
        '处理耗时': f"{processing_time}ms",
        '风险评估': repair_report['风险评估'],
        '处置时效': repair_report['处置时效'],
        '修复方案': repair_report['修复方案'],
        '巡检建议': repair_report['巡检建议'],
        '缺陷详情': [],
    }

    for d in detections:
        cls_cn = d.get('class_cn', CLASS_NAME_MAP.get(d['class'], d['class']))
        severity = d.get('severity', 'light')
        report['缺陷详情'].append({
            '类别': cls_cn,
            '严重程度': SEVERITY_NAME_MAP.get(severity, severity),
            '置信度': round(d['confidence'], 2),
            '边界框': d['bbox'],
        })

    return report


def _detect_image_core(image, conf_threshold, enable_enhance, ai_advice=False, mode="image"):
    init_models()
    start_time = time.time()
    processed_image = image.copy()

    if enable_enhance and enhancer:
        quality = analyze_image_quality(image)
        if quality.get('is_dark') or quality.get('is_overexposed'):
            processed_image = enhancer.enhance(image)

    detections = detector.predict(processed_image, conf=conf_threshold)
    result_image = visualize_detection(processed_image, detections)
    processing_time = round((time.time() - start_time) * 1000, 2)
    report = _report(detections, processing_time)
    if ai_advice:
        report = _apply_ai_advice(report, mode)
    return result_image, report


def _file_path(file):
    if isinstance(file, (str, Path)):
        return Path(file)
    if isinstance(file, dict):
        return Path(file.get('path') or file.get('name'))
    return Path(getattr(file, 'name', file))


def _defect_rows(report):
    return [
        [
            item.get('类别', ''),
            item.get('严重程度', ''),
            item.get('置信度', ''),
            str(item.get('边界框', '')),
        ]
        for item in report.get('缺陷详情', [])
    ]


def _batch_rows(report):
    return [
        [
            item.get('图片', ''),
            item.get('缺陷数', 0),
            item.get('风险评估', ''),
            item.get('输出', ''),
        ]
        for item in report.get('详情', [])
    ]


def _risk_tone(risk):
    text = str(risk)
    if text.strip() in {"无", "-", "未评估", "[]", "{}"}:
        return "无"
    if any(word in text for word in ["高", "严重", "紧急"]):
        return "高优先级"
    if any(word in text for word in ["中", "关注"]):
        return "中优先级"
    if any(word in text for word in ["低风险", "未识别", "良好"]):
        return "低风险"
    return "常规跟踪"


def _display_value(value, empty="无"):
    if value is None:
        return empty
    if isinstance(value, (list, tuple, set)):
        cleaned = [_display_value(item, empty="").strip() for item in value]
        cleaned = [item for item in cleaned if item]
        return "；".join(cleaned) if cleaned else empty
    if isinstance(value, dict):
        if not value:
            return empty
        parts = []
        for key, item in value.items():
            text = _display_value(item, empty="")
            if text:
                parts.append(f"{key}: {text}")
        return "；".join(parts) if parts else empty
    text = str(value).strip()
    if not text or text in {"-", "[]", "{}", "None", "null"}:
        return empty
    return text


def _overview_html(report, mode="image"):
    if '错误' in report:
        return f"""
        <div class="empty-state">
          <span>任务异常</span>
          <strong>任务未执行</strong>
          <p>{report['错误']}</p>
        </div>
        """

    if mode == "batch":
        return f"""
        <div class="metric-row">
          <div class="metric"><span>总图片数</span><strong>{report.get('总图片数', 0)}</strong></div>
          <div class="metric"><span>成功检测</span><strong>{report.get('成功检测', 0)}</strong></div>
          <div class="metric"><span>失败文件</span><strong>{report.get('失败', 0)}</strong></div>
          <div class="metric"><span>输出目录</span><strong>{Path(report.get('输出目录', '-')).name}</strong></div>
        </div>
        """

    if mode == "video":
        info = report.get('视频信息', {})
        result = report.get('检测结果', {})
        return f"""
        <div class="metric-row">
          <div class="metric"><span>总缺陷数</span><strong>{result.get('总缺陷数', 0)}</strong></div>
          <div class="metric"><span>检测帧数</span><strong>{result.get('检测帧数', 0)}</strong></div>
          <div class="metric"><span>分辨率</span><strong>{info.get('分辨率', '-')}</strong></div>
          <div class="metric"><span>文件大小</span><strong>{info.get('文件大小', '-')}</strong></div>
        </div>
        """

    risk = report.get('风险评估', '未评估')
    return f"""
    <div class="metric-row">
      <div class="metric"><span>缺陷总数</span><strong>{report.get('总缺陷数', 0)}</strong></div>
      <div class="metric"><span>风险等级</span><strong>{_risk_tone(risk)}</strong></div>
      <div class="metric"><span>处置时效</span><strong>{_display_value(report.get('处置时效'))}</strong></div>
      <div class="metric"><span>处理耗时</span><strong>{_display_value(report.get('处理耗时'))}</strong></div>
    </div>
    """


def _advice_html(report, mode="image"):
    if '错误' in report:
        return f"""
        <div class="empty-state">
          <span>处置建议</span>
          <strong>暂无建议</strong>
          <p>{report['错误']}</p>
        </div>
        """

    return f"""
    <div class="advice-grid">
      <div class="advice-item"><span>风险评估</span><strong>{_display_value(report.get('风险评估'))}</strong></div>
      <div class="advice-item"><span>处置时效</span><strong>{_display_value(report.get('处置时效'))}</strong></div>
      <div class="advice-item"><span>修复方案</span><strong>{_display_value(report.get('修复方案'))}</strong></div>
      <div class="advice-item"><span>巡检建议</span><strong>{_display_value(report.get('巡检建议'))}</strong></div>
    </div>
    """


def detect_image(image, conf_threshold, enable_enhance):
    if image is None:
        report = {'错误': '请先上传图片'}
        return None, _overview_html(report), _advice_html(report), [], report

    result_image, report = _detect_image_core(image, conf_threshold, enable_enhance, ai_advice=True, mode="image")
    return result_image, _overview_html(report), _advice_html(report), _defect_rows(report), report


def detect_image_folder(files, conf_threshold, enable_enhance):
    if not files:
        report = {'错误': '请上传图片文件夹或多张图片'}
        return [], _overview_html(report), _advice_html(report), [], report

    output_dir = ROOT / 'outputs' / 'gradio_images' / str(int(time.time()))
    output_dir.mkdir(parents=True, exist_ok=True)

    gallery = []
    details = []
    failed = []

    for file in files:
        path = _file_path(file)
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue

        image = cv2.imread(str(path))
        if image is None:
            failed.append(str(path))
            continue

        result_image, report = _detect_image_core(image, conf_threshold, enable_enhance)
        out_path = output_dir / f"{path.stem}_detected.jpg"
        cv2.imwrite(str(out_path), result_image)
        gallery.append(str(out_path))
        details.append({
            '图片': path.name,
            '输出': str(out_path),
            '缺陷数': report.get('总缺陷数', 0),
            '风险评估': report.get('风险评估'),
        })

    report = {
        '总图片数': len(files),
        '成功检测': len(details),
        '失败': len(failed),
        '输出目录': str(output_dir),
        '详情': details,
        '失败文件': failed,
    }
    report = _apply_ai_advice(report, "batch")
    return gallery, _overview_html(report, "batch"), _advice_html(report, "batch"), _batch_rows(report), report


def detect_video(video_file, conf_threshold, enable_enhance):
    if not video_file:
        report = {'错误': '请先上传视频'}
        return None, _overview_html(report), _advice_html(report), report

    init_models()
    input_path = _file_path(video_file)
    output_dir = ROOT / 'outputs' / 'videos'
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / f"detected_{int(time.time())}.mp4"

    try:
        video_processor.enhancer = enhancer if enable_enhance else None
        results = video_processor.process_video(
            str(input_path),
            output_path=str(output_path),
            conf_threshold=conf_threshold,
            frame_interval=1,
            show_progress=False,
        )

        if not output_path.exists() or output_path.stat().st_size == 0:
            report = {'错误': '视频文件未生成'}
            return None, _overview_html(report), _advice_html(report), report

        total_defects = sum(len(r.get('detections', [])) for r in results['frame_results'])
        report = {
            '视频信息': {
                '输出文件': str(output_path),
                '文件大小': f"{output_path.stat().st_size / 1024 / 1024:.2f} MB",
                '总帧数': results['total_frames'],
                'FPS': results['fps'],
                '分辨率': f"{results['width']}x{results['height']}",
            },
            '检测结果': {
                '状态': '处理完成',
                '检测帧数': len(results['frame_results']),
                '总缺陷数': total_defects,
            },
        }
        report = _apply_ai_advice(report, "video")
        return str(output_path), _overview_html(report, "video"), _advice_html(report, "video"), report
    except Exception as e:
        report = {'错误': f'视频处理失败: {e}'}
        return None, _overview_html(report), _advice_html(report), report


def detect_camera(frame, conf_threshold, enable_enhance):
    if frame is None:
        return None, EMPTY_STATE, EMPTY_STATE, [], {}
    result_image, report = _detect_image_core(frame, conf_threshold, enable_enhance, ai_advice=True, mode="camera")
    return result_image, _overview_html(report), _advice_html(report), _defect_rows(report), report


def detect_image_ui(image, conf_threshold):
    result_image, overview, advice, _, report = detect_image(image, conf_threshold, False)
    return result_image, overview, advice, report


def detect_image_folder_ui(files, conf_threshold):
    gallery, overview, advice, _, report = detect_image_folder(files, conf_threshold, False)
    return gallery, overview, advice, report


def detect_video_ui(video_file, conf_threshold):
    output_video, overview, advice, report = detect_video(video_file, conf_threshold, False)
    return output_video, overview, advice, report


def detect_camera_ui(frame, conf_threshold):
    result_image, overview, advice, _, report = detect_camera(frame, conf_threshold, False)
    return result_image, overview, advice, report


def _image_data_url(path, max_width=220, quality=74):
    image = cv2.imread(str(path))
    if image is None:
        return None
    height, width = image.shape[:2]
    if width > max_width:
        scale = max_width / width
        image = cv2.resize(image, (max_width, max(1, int(height * scale))), interpolation=cv2.INTER_AREA)
    ok, buffer = cv2.imencode(".jpg", image, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    encoded = base64.b64encode(buffer).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def _orbit_sources():
    global ORBIT_IMAGE_CACHE
    if ORBIT_IMAGE_CACHE is not None:
        return ORBIT_IMAGE_CACHE

    sources = []
    for rel_path in ORBIT_IMAGE_PATHS:
        full_path = ROOT / rel_path
        if not full_path.exists():
            continue
        source = _image_data_url(full_path, max_width=160, quality=72)
        if source:
            sources.append(source)

    ORBIT_IMAGE_CACHE = sources
    return ORBIT_IMAGE_CACHE


def _gallery_sources():
    global GALLERY_IMAGE_CACHE
    if GALLERY_IMAGE_CACHE is not None:
        return GALLERY_IMAGE_CACHE

    paths = sorted(
        path for path in GALLERY_IMAGE_DIR.glob("*")
        if path.suffix.lower() in IMAGE_SUFFIXES
    )[:12]
    items = []
    for index, path in enumerate(paths):
        source = _image_data_url(path, max_width=260, quality=76)
        if source:
            items.append({
                "src": source,
                "name": path.stem.replace("_", " "),
                "index": index + 1,
            })

    GALLERY_IMAGE_CACHE = items
    return GALLERY_IMAGE_CACHE


def _feature_sources():
    sources = [item["src"] for item in _gallery_sources()[:4]]
    if len(sources) < 4:
        sources.extend(_orbit_sources())
    if not sources:
        return [""] * 4
    while len(sources) < 4:
        sources.append(sources[len(sources) % len(sources)])
    return sources[:4]


def _orbit_html():
    items = []
    for index, src in enumerate(_orbit_sources()):
        items.append(
            f'<img class="orbit-thumb" style="--orbit-i:{index}; --orbit-start:{index * 20}%" '
            f'src="{src}" alt="" draggable="false">'
        )
    return f"""
    <div class="orbit-sample" aria-hidden="true">
      <div class="orbit-track"></div>
      {''.join(items)}
      <div class="orbit-core"></div>
    </div>
    """


def _home_gallery_html():
    items = _gallery_sources()
    if not items:
        return ""
    cards_html = []
    for item in items:
        cards_html.append(f"""
        <figure class="gallery-card">
          <img src="{item['src']}" alt="" draggable="false">
          <figcaption>
            <span>训练样本 {item['index']:02d}</span>
            <strong>{item['name']}</strong>
          </figcaption>
        </figure>
        """)
    return f"""
    <section class="dataset-gallery" tabindex="0" aria-label="道路训练样本画廊">
      <div class="gallery-copy">
        <h2>训练样本轨道</h2>
        <p>来自 RDD2022 YOLO 训练集的真实道路图像，可拖动或滚轮浏览。</p>
      </div>
      <div class="gallery-stage" aria-hidden="true">
        <div class="gallery-rail"></div>
        {''.join(cards_html)}
      </div>
    </section>
    """


def _nav_html():
    return """
    <div class="top-nav">
      <a class="brand-lockup" href="/">
        <span class="brand-mark">RD</span>
        <span class="brand-text"><strong>RoadDefect AI</strong><span>道路缺陷智能巡检系统</span></span>
      </a>
      <div class="nav-links">
        <a href="/">首页</a>
        <a href="/image">单图检测</a>
        <a href="/batch">批量检测</a>
        <a href="/video">视频检测</a>
        <a href="/camera">摄像头</a>
        <a href="/about">关于我们</a>
        <button type="button" data-bug-open aria-expanded="false">BUG 反馈</button>
      </div>
    </div>
    <div class="bug-modal" role="dialog" aria-modal="true" aria-label="BUG 反馈">
      <div class="bug-card">
        <span>反馈通道</span>
        <strong>BUG 反馈</strong>
        <p>请把问题现象、复现步骤、输入文件类型和浏览器信息发到以下邮箱。</p>
        <a href="mailto:2176858921@qq.com">2176858921@qq.com</a>
      </div>
    </div>
    """


def _home_page():
    feature_sources = _feature_sources()
    with gr.Column(elem_classes=["app-shell"]):
        gr.HTML(_nav_html())
        gr.HTML(f"""
        <section class="hero">
          <div>
            <h1>道路缺陷检测<br>不止识别</h1>
            <p>
              面向实验室、道路巡检和算法验证场景，将图像、视频与实时摄像头输入转化为可复核的缺陷结果、风险判断和处置建议。
            </p>
            <div class="cta-row">
              <a class="primary-link" href="/image">开始单图检测</a>
              <a href="/video">进入视频分析</a>
              <a href="/camera">打开实时检测</a>
            </div>
            <div class="hero-grid">
              <div class="hero-proof"><span>模型文件</span><strong>{best_model_path.name}</strong></div>
              <div class="hero-proof"><span>运行状态</span><strong>{MODEL_STATUS}</strong></div>
              <div class="hero-proof"><span>输出内容</span><strong>图像 + 报告 + 建议</strong></div>
            </div>
          </div>
          <div class="scanner-scene" aria-hidden="true">
            <div class="road-plane"></div>
            <div class="scan-band"></div>
            <div class="scan-pin a"></div>
            <div class="scan-pin b"></div>
            <div class="scan-card one"><strong>裂缝 0.92</strong><span>线性裂缝已定位</span></div>
            <div class="scan-card two"><strong>坑洞 0.88</strong><span>坑洞风险待复核</span></div>
          </div>
        </section>
        {_home_gallery_html()}
        <section class="feature-swap" aria-label="功能入口">
          <div class="feature-swap-copy">
            <h2>进入检测工作流</h2>
            <p>四类输入拆分为独立页面，保持推理、复核和结果查看的边界清晰。</p>
            <button type="button" data-swap-next>切换功能</button>
          </div>
          <div class="swap-stack">
            <a class="swap-card pixel-card" href="/image"><img class="swap-card-image" src="{feature_sources[0]}" alt="" draggable="false"><span>图像</span><strong>单图精检</strong><p>上传单张道路图像，快速检查裂缝与坑洞。</p><em>进入单图检测</em></a>
            <a class="swap-card pixel-card" href="/batch"><img class="swap-card-image" src="{feature_sources[1]}" alt="" draggable="false"><span>批处理</span><strong>批量巡检</strong><p>面向数据集抽检和路段样本复核。</p><em>进入批量检测</em></a>
            <a class="swap-card pixel-card" href="/video"><img class="swap-card-image" src="{feature_sources[2]}" alt="" draggable="false"><span>视频</span><strong>视频分析</strong><p>对道路视频执行帧级识别并输出复核摘要。</p><em>进入视频检测</em></a>
            <a class="swap-card pixel-card" href="/camera"><img class="swap-card-image" src="{feature_sources[3]}" alt="" draggable="false"><span>实时</span><strong>实时摄像头</strong><p>接入本机摄像头进行现场验证和快速预检。</p><em>进入摄像头检测</em></a>
          </div>
        </section>
        """)


def _workspace_header(title, description):
    gr.HTML(f"""
    <section class="page-hero">
      <div>
        <h1>{title}</h1>
        <p>{description}</p>
      </div>
      <div>
        <div class="status-chip">模型状态 {MODEL_STATUS}</div>
        <div class="page-visual" aria-hidden="true">{_orbit_html()}</div>
      </div>
    </section>
    """)


def _about_page():
    with gr.Column(elem_classes=["app-shell", "route-shell"]):
        gr.HTML(_nav_html())
        _workspace_header("关于我们", "面向道路缺陷识别实验与验证的本地化 AI 巡检项目。")
        gr.HTML("""
        <section class="about-manifest">
          <h2 class="scroll-reveal"><span class="scroll-reveal-text">RoadDefect AI 将道路图像、视频和摄像头输入转化为可复核的缺陷结果</span></h2>
        </section>
        <section class="about-grid">
          <div class="about-card pixel-card">
            <span>本地检测入口</span>
            <h2>覆盖单图、批量、视频和摄像头</h2>
            <p>四类输入拆分为独立页面，便于研究人员快速完成样本验证、路段抽检和现场预检。</p>
          </div>
          <div class="about-card pixel-card">
            <span>模型推理</span>
            <h2>基于 YOLOv8 识别裂缝与坑洞</h2>
            <p>保留置信度调节，支持不同质量道路样本下的快速推理与对比。</p>
          </div>
          <div class="about-card pixel-card">
            <span>结果展示</span>
            <h2>输出标注图和关键摘要</h2>
            <p>检测后直接呈现缺陷数量、风险等级、处理耗时和输出文件，减少人工翻查成本。</p>
          </div>
          <div class="about-card pixel-card">
            <span>AI 建议</span>
            <h2>生成风险判断与复核动作</h2>
            <p>基于检测结果整理处置时效、修复方向和巡检建议，用于辅助后续人工复核。</p>
          </div>
        </section>
        """)


def _ai_dock_panel(intro):
    report_state = gr.State({})
    gr.HTML("""
    <div class="ai-dock-tabs" role="tablist" aria-label="AI 面板模式">
      <button type="button" class="is-active" data-ai-mode="advice">处置建议</button>
      <button type="button" data-ai-mode="chat">问问我？</button>
    </div>
    """)
    gr.HTML(f"<p>{intro}</p>")
    advice = gr.HTML(EMPTY_STATE, elem_classes=["ai-advice-pane"])
    with gr.Column(elem_classes=["ai-chat-pane"]):
        gr.HTML('<p class="ai-chat-note">基于最近一次检测结果回答。当前模型读取的是检测报告、缺陷统计和风险摘要。</p>')
        question = gr.Textbox(
            label=None,
            show_label=False,
            placeholder="例如：这张图需要马上维修吗？视频里风险最高的点是什么？",
            lines=3,
        )
        ask_btn = gr.Button("发送问题", variant="primary")
        answer = gr.Markdown("完成一次检测后，可以在这里追问结果。", elem_classes=["ai-chat-answer"])
    return report_state, advice, question, ask_btn, answer


def _image_page():
    with gr.Column(elem_classes=["app-shell", "route-shell"]):
        gr.HTML(_nav_html())
        _workspace_header("单图检测", "上传单张道路图像，输出缺陷标注、风险摘要和处置建议。")
        with gr.Row(elem_classes=["workspace", "route-workspace"]):
            with gr.Column(scale=1, min_width=320, elem_classes=["control-card"]):
                gr.HTML("<h2>检测配置</h2><p>默认阈值适合首轮筛查；需要复核时再调整置信度。</p>")
                input_img = gr.Image(label=None, show_label=False, type="numpy", sources=["upload"], height=420)
                conf_slider = gr.Slider(0.1, 1.0, value=0.2, label="置信度阈值", step=0.01)
                detect_btn = gr.Button("运行单图检测", variant="primary")

            with gr.Column(scale=1, min_width=420, elem_classes=["result-stack"]):
                with gr.Group(elem_classes=["result-card"]):
                    gr.HTML("<h2>检测结果</h2>")
                    output_img = gr.Image(label=None, show_label=False, height=650, elem_classes=["result-media"])
                    image_overview = gr.HTML(EMPTY_STATE)

            with gr.Column(scale=1, min_width=320, elem_classes=["advice-stack"]):
                with gr.Group(elem_classes=["ai-card"]):
                    image_report_state, image_advice, image_question, image_ask_btn, image_answer = _ai_dock_panel(
                        "基于检测结果汇总风险、时效和复核动作。"
                    )

    detect_btn.click(
        detect_image_ui,
        inputs=[input_img, conf_slider],
        outputs=[output_img, image_overview, image_advice, image_report_state],
    )
    image_ask_btn.click(
        _ask_image_ai,
        inputs=[image_question, image_report_state],
        outputs=[image_answer],
    )


def _batch_page():
    with gr.Column(elem_classes=["app-shell", "route-shell"]):
        gr.HTML(_nav_html())
        _workspace_header("批量检测", "上传图片文件夹或多张样本图，输出结果图库、批量摘要和汇总建议。")
        with gr.Row(elem_classes=["workspace", "route-workspace"]):
            with gr.Column(scale=1, min_width=320, elem_classes=["control-card"]):
                gr.HTML("<h2>批处理配置</h2><p>适合数据集抽检、路段样本复核和算法对比实验。</p>")
                folder_files = gr.File(
                    label=None,
                    show_label=False,
                    file_count="directory",
                    file_types=[".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"],
                    type="filepath",
                )
                folder_conf_slider = gr.Slider(0.1, 1.0, value=0.2, label="置信度阈值", step=0.01)
                folder_detect_btn = gr.Button("运行批量检测", variant="primary")

            with gr.Column(scale=1, min_width=420, elem_classes=["result-stack"]):
                with gr.Group(elem_classes=["result-card"]):
                    gr.HTML("<h2>结果图库</h2>")
                    folder_gallery = gr.Gallery(label=None, show_label=False, columns=3, height=650)
                    folder_overview = gr.HTML(EMPTY_STATE)

            with gr.Column(scale=1, min_width=320, elem_classes=["advice-stack"]):
                with gr.Group(elem_classes=["ai-card"]):
                    folder_report_state, folder_advice, folder_question, folder_ask_btn, folder_answer = _ai_dock_panel(
                        "从缺陷分布中提取优先复核样本和数据质量提示。"
                    )

    folder_detect_btn.click(
        detect_image_folder_ui,
        inputs=[folder_files, folder_conf_slider],
        outputs=[folder_gallery, folder_overview, folder_advice, folder_report_state],
    )
    folder_ask_btn.click(
        _ask_batch_ai,
        inputs=[folder_question, folder_report_state],
        outputs=[folder_answer],
    )


def _video_page():
    with gr.Column(elem_classes=["app-shell", "route-shell"]):
        gr.HTML(_nav_html())
        _workspace_header("视频检测", "对道路视频执行帧级识别，输出可回放结果、视频摘要和复核建议。")
        with gr.Row(elem_classes=["workspace", "route-workspace"]):
            with gr.Column(scale=1, min_width=320, elem_classes=["control-card"]):
                gr.HTML("<h2>视频任务配置</h2><p>视频处理耗时与长度、分辨率和模型设备有关。</p>")
                input_video = gr.File(label=None, show_label=False, file_types=[".mp4", ".avi", ".mov", ".mkv"], type="filepath")
                video_conf_slider = gr.Slider(0.1, 1.0, value=0.2, label="置信度阈值", step=0.01)
                video_detect_btn = gr.Button("运行视频检测", variant="primary")

            with gr.Column(scale=1, min_width=420, elem_classes=["result-stack"]):
                with gr.Group(elem_classes=["result-card"]):
                    gr.HTML("<h2>检测视频</h2>")
                    output_video = gr.Video(label=None, show_label=False, height=650)
                    video_overview = gr.HTML(EMPTY_STATE)

            with gr.Column(scale=1, min_width=320, elem_classes=["advice-stack"]):
                with gr.Group(elem_classes=["ai-card"]):
                    video_report_state, video_advice, video_question, video_ask_btn, video_answer = _ai_dock_panel(
                        "结合缺陷数量、帧级结果和输出文件给出复核路径。"
                    )

    video_detect_btn.click(
        detect_video_ui,
        inputs=[input_video, video_conf_slider],
        outputs=[output_video, video_overview, video_advice, video_report_state],
    )
    video_ask_btn.click(
        _ask_video_ai,
        inputs=[video_question, video_report_state],
        outputs=[video_answer],
    )


def _camera_page():
    with gr.Column(elem_classes=["app-shell", "route-shell"]):
        gr.HTML(_nav_html())
        _workspace_header("摄像头检测", "接入本机摄像头进行实时识别，适合现场验证和快速预检。")
        with gr.Row(elem_classes=["workspace", "route-workspace"]):
            with gr.Column(scale=1, min_width=320, elem_classes=["control-card"]):
                gr.HTML("<h2>实时输入</h2><p>摄像头流会持续触发检测，建议按设备性能调节阈值和增强选项。</p>")
                cam_input = gr.Image(sources=["webcam"], type="numpy", streaming=True, label=None, show_label=False, height=420)
                cam_conf_slider = gr.Slider(0.1, 1.0, value=0.2, label="置信度阈值", step=0.01)

            with gr.Column(scale=1, min_width=420, elem_classes=["result-stack"]):
                with gr.Group(elem_classes=["result-card"]):
                    gr.HTML("<h2>实时结果</h2>")
                    cam_output = gr.Image(label=None, show_label=False, height=650, elem_classes=["result-media"])
                    cam_overview = gr.HTML(EMPTY_STATE)

            with gr.Column(scale=1, min_width=320, elem_classes=["advice-stack"]):
                with gr.Group(elem_classes=["ai-card"]):
                    cam_report_state, cam_advice, cam_question, cam_ask_btn, cam_answer = _ai_dock_panel(
                        "持续监测实时画面，出现缺陷时给出处置提示。"
                    )

    cam_input.stream(
        detect_camera_ui,
        inputs=[cam_input, cam_conf_slider],
        outputs=[cam_output, cam_overview, cam_advice, cam_report_state],
    )
    cam_ask_btn.click(
        _ask_camera_ai,
        inputs=[cam_question, cam_report_state],
        outputs=[cam_answer],
    )


with gr.Blocks(title="RoadDefect AI") as demo:
    _home_page()

with demo.route("单图检测", "/image", show_in_navbar=False):
    _image_page()

with demo.route("批量检测", "/batch", show_in_navbar=False):
    _batch_page()

with demo.route("视频检测", "/video", show_in_navbar=False):
    _video_page()

with demo.route("摄像头检测", "/camera", show_in_navbar=False):
    _camera_page()

with demo.route("关于我们", "/about", show_in_navbar=False):
    _about_page()


if __name__ == "__main__":
    import warnings
    warnings.filterwarnings("ignore", category=DeprecationWarning)

    try:
        demo.launch(
            server_name="127.0.0.1",
            server_port=7860,
            theme=APP_THEME,
            css=APP_CSS,
            js=APP_JS,
            head=APP_HEAD,
            footer_links=[],
        )
    except Exception as e:
        if "ConnectionResetError" in str(e) or "WinError 10054" in str(e):
            print("WebSocket连接正常断开，无需处理")
        else:
            raise
