# The newcomer test (D-079)

The newcomer's role can be held by an agent. The built-in `Explore` agent starts without the project's instructions
(CLAUDE.md and its imports), so it sees the repository as a new collaborator does. The lead gives it this file's
"Prompt" section verbatim, at gate G2 of the hub redesign and after any change to the onboarding path. Its report goes
to `runs/impl_logs/newcomer/<date>.md`. Every gap it reports becomes a backlog item or a fix to the docs.

## Prompt

You are new to the repository in the current directory. You know nothing about it beyond what its files tell you.
Start from `README.md` and the hub's newcomer screen (`docs/hub/out/hub.html`, module «Новичку» or «Команда и
правила»), and follow only links and paths that the documents give you. Do not search the whole tree for answers; a
newcomer would not know where to look. Answer these five questions, and for each one give:

- the answer;
- the file and line where you found it;
- the documents you opened on the way, in order;
- an estimate of the minutes a person would need for the same path.

1. What is this project for, in two sentences?
2. Where do you see what is being worked on now and what comes next?
3. Why was the current default network chosen? Name the decision that records it.
4. How do you run the fast test suite on this machine? Give the exact command.
5. Which task should a newcomer take first, and where are its acceptance criteria?

Then list every **gap**: a question you could not answer from the documents, a link or path that did not exist, a term
used before it was explained, or two documents that disagree. Say which document should have answered it. Report
facts only; do not propose redesigns.
