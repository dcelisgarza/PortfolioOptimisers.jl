#!/usr/bin/env bash
# The verdict of the suite over its parts (#3110, ADR 0003). The `verdict` job of `ReusableTest.yml`
# runs it, and a session can run it by hand on a run that ended:
#
#     RESULT=success SUITE="Julia 1 - ubuntu-latest - x64 - push" RUN_ID=<id> \
#         GH_REPO=dcelisgarza/PortfolioOptimisers.jl bash .github/suite_verdict.sh
#
# By hand, `RESULT` must be the real result of the matrix.
#
# A merge into `main` waits for this verdict, so it is green only on three facts together:
#
# 1. `RESULT`, which is `needs.test.result`, is `success`. It is the one result that GitHub gives for
#    all the jobs of the matrix.
# 2. The API names each part, `Part <k>-of-<n> - <SUITE>`, for each k of 1 to n and no other. The
#    number n is `parts` of `test/suite_times.toml`, and not a count of the names, so a matrix that
#    lost a part does not pass. The test of the matrix runs inside a part, so it cannot find that.
# 3. The last result of each part is `success`. No other word passes, and no result does not pass.
#
# The result of a job can reach the API late: 87 s after its end in run 51761780925. The script tries
# for about four minutes, and a part with no result after that is red, also when `RESULT` is
# `success`. A late result can hide an earlier `failure` of the part, because GitHub does not document
# `RESULT` for a run of the failed jobs again.
#
# An API that does not answer is thus red, after some tries. "Re-run failed jobs" then runs this job
# alone, because the parts are green.
#
# A run of the failed jobs again does not run the green parts, so a part can have its last result in
# an earlier attempt. The script reads every attempt and keeps the last one of each part.
#
# A part that lost its runner reads `failure`, and one that reached `timeout-minutes` reads
# `cancelled`. The page of its job says which.
set -euo pipefail

: "${RESULT:?the result of the test jobs}" "${SUITE:?the name of the suite}"
: "${RUN_ID:?the id of the run}" "${GH_REPO:?owner/repo}"
SUMMARY="${GITHUB_STEP_SUMMARY:-/dev/null}"
TIMES="${TIMES:-$(dirname "$0")/../test/suite_times.toml}"
# The seconds before each new try. When `RESULT` is not `success`, no answer can make the verdict
# green, so the script tries one time. The next push waits for the end of a cancelled run.
PAUSES="${PAUSES-5 10 20 40 60 120}"
[ "$RESULT" = success ] || PAUSES=""

n="$(sed -nE 's/^parts = ([1-9][0-9]*)$/\1/p' "$TIMES")"
[ -n "$n" ] || { echo "::error::$TIMES does not state the number of parts."; exit 1; }
want="$(for ((k = 1; k <= n; k++)); do echo "$k-of-$n"; done)"

# One line for each part, `<part> <result> <url>`. No line when the API or `jq` fails. A job with no
# conclusion reads `no-result`.
read_parts() {
    local jobs
    jobs="$(gh api --paginate "repos/$GH_REPO/actions/runs/$RUN_ID/jobs?filter=all&per_page=100")" || return 0
    jq -rs --arg suite "$SUITE" '
        [.[].jobs[]
         | (.name | split(" / ") | last) as $name
         | select(($name | startswith("Part ")) and ($name | endswith(" - " + $suite)))
         | {part: ($name | split(" ")[1]), attempt: .run_attempt,
            result: (.conclusion // "no-result"), url: .html_url}]
        | group_by(.part) | map(max_by(.attempt)) | sort_by(.part | split("-")[0] | tonumber)
        | .[] | "\(.part) \(.result) \(.url)"' <<< "$jobs" || true
}

# Whether each part of `want` has a result, good or bad.
complete() {
    local part
    for part in $want; do
        grep -qE "^$part " <<< "$parts" || return 1
    done
    ! grep -qE '^[^ ]+ no-result ' <<< "$parts"
}

parts="$(read_parts)"
for pause in $PAUSES; do
    ! complete || break
    echo "The API did not give a result for each part. The next try is in $pause s."
    sleep "$pause"
    parts="$(read_parts)"
done

status=0
red() {
    status=1
    echo "::error::$1"
}
{
    echo "| Part | Result |"
    echo "| --- | --- |"
} >> "$SUMMARY"
[ "$RESULT" = success ] || red "GitHub gives the parts together the result: $RESULT."
[ -n "$parts" ] || red "The API named no part of the run $RUN_ID."
for part in $want; do
    if ! grep -qE "^$part " <<< "$parts"; then
        red "Part $part of the suite is missing: the API names no job for it."
        echo "| $part | missing |" >> "$SUMMARY"
    fi
done
while read -r part result url; do
    [ -n "$part" ] || continue
    echo "Part $part: $result  $url"
    echo "| [$part]($url) | $result |" >> "$SUMMARY"
    [ "$result" = success ] || red "Part $part of the suite: $result. $url"
    grep -qxF "$part" <<< "$want" || red "Part $part is not a part of the $n that $(basename "$TIMES") states."
done <<< "$parts"

if [ "$status" = 0 ]; then
    verdict="The suite passed: each of the $n parts is green."
else
    verdict="The suite has no green verdict. The errors above name each part that is red or missing."
fi
echo "$verdict"
printf '\n%s\n' "$verdict" >> "$SUMMARY"
exit "$status"
