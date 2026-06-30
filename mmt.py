import json
import re
from datetime import datetime
from playwright.sync_api import sync_playwright

HOLIDAY_API_KEYWORDS = (
    "holiday", "package", "listing", "search", "result",
    "holidays", "pkg", "landscape",
)

REAL_PACKAGE_KEYS = frozenset({
    "listingPricingDetails",
    "listingPackageVariantsDetails",
    "packageDetailDeepLink",
    "inclusions",
    "heroImages",
})

CATEGORY_KEYS = frozenset({
    "groupKey",
    "criterias",
    "groupCards",
    "destinationThemes",
    "packagesCount",
})

JUNK_NAMES = frozenset({
    "goa",
    "all packages",
    "honeymoon",
    "north goa stays",
    "beach side stays",
    "hotel deals",
    "villas, homestays & more",
    "south goa shore escapes",
    "last minute deals",
    "premium stays",
    "north & south - split stays",
})

DOM_JUNK_PATTERNS = [
    re.compile(r"^starting from$", re.I),
    re.compile(r"^filters$", re.I),
    re.compile(r"^sorted by:", re.I),
    re.compile(r"^goa packages$", re.I),
    re.compile(r"^\d+ more options", re.I),
    re.compile(r"^book this", re.I),
    re.compile(r"^no cost emi", re.I),
    re.compile(r"^this price is lower", re.I),
]

PACKAGE_URL = (
    "https://holidayz.makemytrip.com/holidays/india/search"
    "?fromSearchWidget=true"
    "&searchDep=Goa"
    "&dest=Goa"
    "&destValue=Goa"
    "&depCity=New%20Delhi"
    "&initd=searchwidget_landing_Goa_notheme"
    "&dateSearched=08%2F07%2F2026"
    "&glp=true"
    "&pdo=true"
    "&rooms=2%2C0%2C0%2C0%2C%2C%2C"
    "&affiliate=MMT"
)


def _is_holiday_response(url: str) -> bool:
    url_lower = url.lower()
    return any(kw in url_lower for kw in HOLIDAY_API_KEYWORDS)


def _is_listing_dict(obj: dict) -> bool:
    keys = set(obj.keys())
    if keys & CATEGORY_KEYS and not (keys & REAL_PACKAGE_KEYS):
        return False
    if keys & REAL_PACKAGE_KEYS:
        return True
    name = obj.get("packageName") or obj.get("pkgName") or obj.get("name")
    return bool(name and obj.get("noOfNights") is not None)


def _is_real_package(pkg: dict) -> bool:
    name = (pkg.get("name") or "").strip()
    if not name:
        return False
    name_lower = name.lower()
    if name_lower in JUNK_NAMES:
        return False
    if any(pat.search(name) for pat in DOM_JUNK_PATTERNS):
        return False

    keys = set(pkg.get("raw_keys") or [])
    if keys & REAL_PACKAGE_KEYS:
        return True
    if keys & CATEGORY_KEYS:
        return False
    if pkg.get("source") == "dom":
        return bool(pkg.get("duration") and len(name) > 10)
    return False


def _walk_json(obj, found):
    """Collect only dicts that look like a holiday listing package."""
    if isinstance(obj, dict):
        if _is_listing_dict(obj):
            keys = set(obj.keys())
            name = (
                obj.get("packageName")
                or obj.get("pkgName")
                or obj.get("name")
                or obj.get("holidayName")
            )
            price = (
                obj.get("price")
                or obj.get("displayPrice")
                or obj.get("totalPrice")
                or obj.get("discountedPrice")
                or obj.get("amount")
            )
            duration = (
                obj.get("duration")
                or obj.get("noOfDays")
                or obj.get("days")
                or obj.get("nights")
                or obj.get("noOfNights")
            )
            if name:
                found.append({
                    "name": name.strip(),
                    "price": price,
                    "duration": duration,
                    "rating": obj.get("rating") or obj.get("userRating"),
                    "package_id": obj.get("packageId") or obj.get("pkgId") or obj.get("id"),
                    "url": obj.get("packageUrl") or obj.get("url") or obj.get("detailUrl"),
                    "source": "api",
                    "raw_keys": list(keys),
                })

        for v in obj.values():
            _walk_json(v, found)

    elif isinstance(obj, list):
        for item in obj:
            _walk_json(item, found)


def _count_dom_package_cards(page) -> int:
    return page.evaluate("""
        () => {
            const selectors = [
                '[data-package-id]',
                'a[href*="/package/"]',
                '[class*="listingCard"]',
                '[class*="packageCard"]',
            ];
            const seen = new Set();
            for (const sel of selectors) {
                document.querySelectorAll(sel).forEach(el => {
                    const text = (el.innerText || '').trim();
                    if (text.length > 15) seen.add(text.slice(0, 80));
                });
            }
            return seen.size;
        }
    """)


def _extract_from_dom(page):
    """Scrape visible package cards from the page."""
    return page.evaluate("""
        () => {
            const packages = [];
            const seen = new Set();
            const junk = /^(starting from|filters|sorted by:|goa packages|\\d+ more options|book this|no cost emi|this price is lower)/i;

            const cards = document.querySelectorAll(
                '[data-package-id], a[href*="/package/"], [class*="listingCard"], [class*="packageCard"]'
            );

            cards.forEach(card => {
                const text = (card.innerText || '').trim();
                if (!text || text.length < 20) return;

                const lines = text.split('\\n').map(l => l.trim()).filter(Boolean);
                const name = lines[0] || '';
                if (!name || seen.has(name) || junk.test(name)) return;
                seen.add(name);

                const linkEl = card.closest('a') || card.querySelector('a[href]') || card;
                const href = linkEl.href || '';
                const priceMatch = text.match(/(?:₹|Rs\\.?\\s*)([\\d,]+)/i);
                const durationMatch = text.match(/(\\d+)\\s*(?:Days?|D)\\s*[/\\s]*(\\d+)\\s*(?:Nights?|N)/i);

                packages.push({
                    name,
                    price: priceMatch ? priceMatch[1].replace(/,/g, '') : null,
                    duration: durationMatch
                        ? `${durationMatch[1]}D/${durationMatch[2]}N`
                        : (text.match(/\\d+\\s*Days?/i)?.[0] || null),
                    url: href || null,
                    source: 'dom',
                });
            });

            return packages;
        }
    """)


def _click_more_options(page):
    """Expand hidden package variants on listing cards."""
    try:
        locators = page.get_by_text(re.compile(r"\d+\s*More Options", re.I))
        for i in range(min(locators.count(), 25)):
            try:
                locators.nth(i).click(timeout=2000)
                page.wait_for_timeout(400)
            except Exception:
                pass
    except Exception:
        pass


def _count_unique_real(packages):
    seen = set()
    for pkg in packages:
        if not _is_real_package(pkg):
            continue
        key = (pkg.get("name") or "").strip().lower()
        if key:
            seen.add(key)
    return len(seen)


def _scroll_until_stable(
    page,
    api_packages,
    *,
    min_wait_ms=2500,
    response_timeout_ms=10000,
    max_stale_rounds=4,
    max_rounds=50,
):
    """
    Scroll to bottom repeatedly until no new packages appear.
    Waits for holiday API responses after each scroll when possible.
    """
    prev_count = _count_unique_real(api_packages)
    stale_rounds = 0

    for round_num in range(1, max_rounds + 1):
        page.evaluate("window.scrollTo(0, document.body.scrollHeight)")
        page.wait_for_timeout(min_wait_ms)

        try:
            with page.expect_response(
                lambda r: _is_holiday_response(r.url) and r.status == 200,
                timeout=response_timeout_ms,
            ):
                page.evaluate("window.scrollBy(0, 400)")
        except Exception:
            page.wait_for_timeout(min_wait_ms)

        _click_more_options(page)
        page.wait_for_timeout(800)

        api_count = _count_unique_real(api_packages)
        dom_count = _count_dom_package_cards(page)
        current_count = max(api_count, dom_count)

        print(
            f"  scroll {round_num}: api={api_count}, dom_cards={dom_count}, "
            f"combined={current_count} (prev={prev_count})"
        )

        if current_count <= prev_count:
            stale_rounds += 1
            if stale_rounds >= max_stale_rounds:
                print(f"  no new packages after {max_stale_rounds} rounds — stopping")
                break
        else:
            stale_rounds = 0
            prev_count = current_count

        page.evaluate("window.scrollBy(0, -200)")
        page.wait_for_timeout(300)


def _merge_packages(api_packages, dom_packages):
    merged = {}
    for pkg in api_packages + dom_packages:
        if not _is_real_package(pkg):
            continue
        name = (pkg.get("name") or "").strip()
        if not name:
            continue
        pkg["name"] = name
        key = name.lower()
        if key not in merged:
            merged[key] = pkg
        else:
            for k, v in pkg.items():
                if v and not merged[key].get(k):
                    merged[key][k] = v
    return list(merged.values())


def scrape_delhi_goa_packages(
    headless: bool = False,
    min_wait_ms: int = 2500,
    response_timeout_ms: int = 10000,
    max_stale_rounds: int = 4,
    max_scroll_rounds: int = 50,
):
    captured_api = []
    api_packages = []

    with sync_playwright() as p:
        browser = p.chromium.launch(headless=headless)
        context = browser.new_context(
            viewport={"width": 1366, "height": 900},
            user_agent=(
                "Mozilla/5.0 (X11; Linux x86_64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
        )
        page = context.new_page()

        def on_response(response):
            if not _is_holiday_response(response.url):
                return
            try:
                body = response.json()
                captured_api.append({"url": response.url, "data": body})
                _walk_json(body, api_packages)
            except Exception:
                pass

        page.on("response", on_response)

        print("Loading search page...")
        page.goto(PACKAGE_URL, wait_until="domcontentloaded", timeout=90000)
        page.wait_for_timeout(6000)

        print("Scrolling until all packages load...")
        _scroll_until_stable(
            page,
            api_packages,
            min_wait_ms=min_wait_ms,
            response_timeout_ms=response_timeout_ms,
            max_stale_rounds=max_stale_rounds,
            max_rounds=max_scroll_rounds,
        )

        dom_packages = _extract_from_dom(page)
        page_title = page.title()

        context.close()
        browser.close()

    packages = _merge_packages(api_packages, dom_packages)

    return {
        "destination": "Goa",
        "departure_city": "New Delhi",
        "search_url": PACKAGE_URL,
        "page_title": page_title,
        "total_packages": len(packages),
        "packages": packages,
        "api_responses_captured": len(captured_api),
        "scraped_at": datetime.now().isoformat(),
    }


def save_packages(result, filename="delhi_goa_packages.json"):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return filename


def print_result(result):
    """Print scraper summary to console."""
    print("\n" + "=" * 60)
    print("SCRAPER RESULT")
    print("=" * 60)
    print(f"Total packages: {result.get('total_packages', 0)}")
    print(f"API responses captured: {result.get('api_responses_captured', 0)}")
    print(f"Scraped at: {result.get('scraped_at')}")
    print("=" * 60)
    for i, pkg in enumerate(result["packages"], 1):
        print(f"{i:3}. {pkg.get('name')} | {pkg.get('price')} | {pkg.get('duration')}")
    print("=" * 60 + "\n")


if __name__ == "__main__":
    print("Scraping Delhi → Goa holiday packages...")
    result = scrape_delhi_goa_packages(headless=False)
    outfile = save_packages(result)
    print_result(result)
    print(f"Saved to {outfile}")
