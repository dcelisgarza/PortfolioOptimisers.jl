#!/usr/bin/env bash
# The version of a pull request into `main` (#2442). `.github/workflows/Version.yml` runs it, and a
# session can run it by hand:
#
#     NUMBER=<pr> HEAD_SHA=<sha> BODY="$(gh pr view <pr> --json body --jq .body)" \
#         GH_REPO=dcelisgarza/PortfolioOptimisers.jl bash .github/version_check.sh
#
# Each pull request into `main` is one release, and the maintainer registers its version when it
# merges. Two rules hold:
#
# 1. A head that changes the code of the package under `src/` or `ext/` holds a `version` above
#    the one of `main`. A change of a workflow, a test or a page alone is no release. A change of
#    a `.md` file under `src/` or `ext/`, or of docstring prose, is no release either (#2459).
#    `code_health/gate_reach.jl` reads the `.jl` files from the merge base of `main` and the head,
#    and only its class `prose` is no release. A `jldoctest` line (`block`) and a string literal
#    (`literal`) are a release, because the class does not show whether the change corrects an
#    output. Any other file, such as `src/24_Report/report.js`, is a release.
# 2. The release notes of the body name the version of the head: the first `vX.Y.Z` after the line
#    `Release notes:`. A body with no such line passes.
#
# The script runs at the root of a clone that holds the head and `main`. `MAIN_REF` names the ref
# of `main` to compare with. It is `main` by default, and a test of an old pull request sets the
# commit of `main` before its merge. Git reads it as `origin/$MAIN_REF` when that ref exists, else
# as `$MAIN_REF`. `JULIA` names the Julia binary, `julia` by default.
set -euo pipefail

: "${NUMBER:?the number of the pull request}" "${HEAD_SHA:?the head commit}" "${GH_REPO:?owner/repo}"
MAIN_REF="${MAIN_REF:-main}"
BODY="${BODY:-}"
JULIA="${JULIA:-julia}"
REACH="$(dirname "$0")/../code_health/gate_reach.jl"

version_at() {
    gh api "repos/$GH_REPO/contents/Project.toml?ref=$1" -H "Accept: application/vnd.github.raw+json" |
        sed -n 's/^version = "\(.*\)"$/\1/p' | head -n 1
}

main_v="$(version_at "$MAIN_REF")"
head_v="$(version_at "$HEAD_SHA")"
echo "The version of main ($MAIN_REF) is $main_v. The version of the head ($HEAD_SHA) is $head_v."
status=0

# The list comes first, so that a failed call stops the job. In one pipeline with `|| true`, it
# gives an empty list, and a release passes as a change of no code.
files="$(gh api --paginate "repos/$GH_REPO/pulls/$NUMBER/files" --jq '.[].filename')"
code="$(printf '%s\n' "$files" | grep -E '^(src|ext)/' | grep -v -E '\.md$' || true)"
release=0
if [ -z "$code" ]; then
    echo "The pull request changes no code file under src/ or ext/, so it needs no new version."
elif [ -n "$(printf '%s\n' "$code" | grep -v -E '\.jl$' || true)" ]; then
    echo "The pull request changes a file under src/ or ext/ that is not Julia source."
    release=1
else
    main_rev="$MAIN_REF"
    if git rev-parse -q --verify "origin/$MAIN_REF^{commit}" >/dev/null; then
        main_rev="origin/$MAIN_REF"
    fi
    base="$(git merge-base "$main_rev" "$HEAD_SHA")"
    # The output goes to a variable first, so that a failed run stops the job and no class is read.
    reach="$("$JULIA" --startup-file=no "$REACH" "$base" "$HEAD_SHA")"
    printf '%s\n' "$reach"
    # Each file of the pull request has a class, so that a stale `main` passes no file unread.
    while IFS= read -r path; do
        if ! grep -q -x -F -e "prose $path" -e "block $path" -e "literal $path" \
            -e "code $path" <<<"$reach"; then
            echo "::error::gate_reach.jl gives no class to $path. Fetch main and the head."
            exit 1
        fi
    done <<<"$code"
    if [ "$(printf '%s\n' "$reach" | tail -n 1)" = "reach prose" ]; then
        echo "The pull request changes only docstring prose under src/ or ext/, so it needs no" \
            "new version."
    else
        release=1
    fi
fi
if [ "$release" = 1 ]; then
    top="$(printf '%s\n%s\n' "$main_v" "$head_v" | sort -V | tail -n 1)"
    if [ "$head_v" = "$main_v" ] || [ "$top" != "$head_v" ]; then
        echo "::error file=Project.toml::The pull request changes code under src/ or ext/, so it" \
            "is a release, and its version $head_v must be above $main_v, the version of main." \
            "The turn push of the merge queue (#2340) merges main and sets it. A merge of main" \
            "through the web page brings back the version of main."
        status=1
    else
        echo "The pull request changes code under src/ or ext/, and its version is above the one" \
            "of main."
    fi
fi

notes="$(printf '%s\n' "$BODY" | sed -n '/^Release notes:/,$p')"
if [ -n "$notes" ]; then
    named="$(printf '%s\n' "$notes" | grep -o -m 1 -E 'v[0-9]+\.[0-9]+\.[0-9]+' | head -n 1 || true)"
    if [ -z "$named" ]; then
        echo "::error::The release notes of the description name no version."
        status=1
    elif [ "${named#v}" != "$head_v" ]; then
        echo "::error file=Project.toml::The release notes of the description name $named, but" \
            "Project.toml holds $head_v. Set the version, or correct the notes."
        status=1
    else
        echo "The release notes name $named, the version of the head."
    fi
else
    echo "The description holds no line 'Release notes:'."
fi
exit "$status"
