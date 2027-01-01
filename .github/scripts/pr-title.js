// Copyright Contributors to the Pyro project.
// SPDX-License-Identifier: Apache-2.0

// Parses pull request titles of the form `<type>(<scope>, ...): <title>`, with an
// optional `[WIP] ` in front, into labels. Shared by pr-title-check.yml,
// which stops CI on an invalid title, and pr-label-apply.yml, which labels the
// pull request.
//
// Run `node .github/scripts/pr-title.js` to check the examples at the bottom.

// Add a line here to support another type.
const TYPE_LABELS = new Map([
  ['fix', ['bug']],
  ['feat', ['enhancement']],
  ['doc', ['documentation']],
  ['docs', ['documentation']],
  ['perf', ['performance']],
  ['refactor', ['refactor']],
  ['test', ['test']],
  ['ci', ['ci', 'github_actions']],
  ['chore', ['maintenance']],
]);

// Submodules share the label of their package: `contrib.hsgp` is `contrib`.
// Any other module is a valid scope, but adds no label.
const SCOPE_LABELS = new Map([
  ['distributions', 'distributions'],
  ['infer', 'inference'],
  ['contrib', 'contrib'],
]);

const INVALID_TITLE_LABEL = 'needs title fix';

const TITLE = /^(?:\[WIP\] +)?([a-z]+)(?:\(([^()]*)\))?: +\S/;
// An issue reference, or a module such as `infer`, `contrib.hsgp` or `contrib/funsor`.
const SCOPE = /^(?:gh-\d+|(?!gh)[a-z]\w*(?:[./]\w+)*)$/;

const HELP =
  'Expected `<type>: <title>` or `<type>(<scope>, ...): <title>`, where <type> is one of ' +
  `${[...TYPE_LABELS.keys()].join(', ')} and each <scope> is an issue (gh-123) or a module ` +
  '(distributions, infer, contrib.hsgp). Example: `fix(gh-123, distributions): correct the mean`. ' +
  'Put `[WIP] ` in front for work in progress.';

// Returns the labels for a title, or null if the title is invalid.
function labelsForTitle(title) {
  const match = TITLE.exec(title);
  if (!match || !TYPE_LABELS.has(match[1])) return null;
  const scopes = match[2] === undefined ? [] : match[2].split(',').map((s) => s.trim());
  if (!scopes.every((s) => SCOPE.test(s))) return null;
  const areas = scopes.map((s) => SCOPE_LABELS.get(s.split(/[./]/)[0])).filter(Boolean);
  return [...new Set([...TYPE_LABELS.get(match[1]), ...areas])];
}

module.exports = { labelsForTitle, INVALID_TITLE_LABEL, HELP };

if (require.main === module) {
  const assert = require('assert');
  const examples = {
    'fix: a': ['bug'],
    'docs: a': ['documentation'],
    'ci: a': ['ci', 'github_actions'],
    'fix(gh-12312): a': ['bug'],
    'fix(util): a': ['bug'],
    'feat(infer): a': ['enhancement', 'inference'],
    'fix(gh-1, distributions, infer): a': ['bug', 'distributions', 'inference'],
    'fix(contrib.hsgp,contrib/funsor): a': ['bug', 'contrib'],
    '[WIP] fix: a': ['bug'],
    '[WIP] feat(gh-1, infer): a': ['enhancement', 'inference'],
    'Add a': null,
    'Fix: a': null,
    'constructor: a': null,
    'fix:a': null,
    'fix: ': null,
    'fix(): a': null,
    'fix(infer,): a': null,
    'fix(gh-abc): a': null,
    'fix(gh123): a': null,
    'fix(#123): a': null,
    '[WIP] a': null,
    '[WIP]fix: a': null,
    'WIP: a': null,
  };
  for (const [title, labels] of Object.entries(examples)) {
    assert.deepStrictEqual(labelsForTitle(title), labels, title);
  }
  console.log('ok');
}
