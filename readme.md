# Deep Learning project and coursework

**DLC Assignment 1 is ready for review in [assignment1/](assignment1/).** Start with its [README](assignment1/README.md), [saved-results notebook](assignment1/notebooks/Assignment1_Review.ipynb) and [reproduction guide](assignment1/docs/REPRODUCIBILITY.md). The assignment compares three network attack detectors on CIC-IDS2017 and includes trained weights and recorded results.

The thesis proposal below is a separate project. Its prototype has not yet been implemented.

## Thesis: continuous authentication using mouse dynamics

**Topic:** Uncertainty-Aware Deep Learning for Continuous Authentication in Web Applications Using Mouse Dynamics.

What happens if a user signs into a web application and another person then takes over the same computer? The account, browser and device stay the same. We investigate how quickly mouse movements can reveal a change of user and when the system has enough evidence to request another login.

Status: the topic, initial dataset and experiment scenario have been selected. Prototype development and measurements are planned.

## Planned prototype

1. **Profile enrollment.** The account owner completes ordinary tasks in several sessions in a test application. The browser records event times, cursor coordinates and mouse-button events. Participants use pseudonyms and consent to the recording.
2. **Checks during use.** A model compares short movement sequences with the owner's profile. For each window, it estimates similarity and prediction stability. During inactivity, it waits for new events.
3. **Decision.** Matching behavior allows work to continue. An ambiguous result causes the system to collect another window. Several consecutive confident mismatches trigger another login. Window lengths and thresholds are selected on a separate calibration partition before the final test.

## Planned comparison

The baseline is Logistic Regression using cursor speed, pauses and intervals between clicks. A temporal convolutional network (1D CNN) will use cursor displacement and time-interval sequences. The same network weights will be evaluated with ordinary prediction and repeated predictions with dropout enabled. Prediction variation in the second mode estimates uncertainty using MC Dropout (Gal and Ghahramani).

Hypothesis: uncertainty awareness can reduce interruptions when the owner changes devices. We will also measure the proportion of detected takeovers and detection delay.

## Data and experiment

The initial dataset is the Balabit Mouse Dynamics Challenge: remote-desktop recordings for ten accounts, with whole-session labels in the public test portion. Impostor use was simulated by assigning another person's recording to an account. These data support owner-versus-other classification. A browser experiment will separately mark the moment of an actual mouse handover within a session.

| Browser scenario | Measurement |
| --- | --- |
| The owner continues with the same mouse | Proportion of normal sessions containing at least one false reauthentication request |
| Another participant continues the same task in an open session | Time from the marked handover to the request, and takeovers missed through the observation period |
| The owner switches from mouse to touchpad | Increase in interruptions caused by a device change for the same person |

Whole sessions will be split into training, calibration and test before creating windows. Participants will complete the same tasks to reduce page-route shortcuts. Models will use the same target false-request rate on calibration. Test results will report the observed false-request rate, takeover detection rate and median delay among detected takeovers.

## Work allocation

| Area | Initial deliverable |
| --- | --- |
| Behavioral biometrics and Deep Learning | Balabit session loader, movement features, baseline and 1D CNN |
| Cybersecurity and uncertainty estimation | Browser event collection, MC Dropout, reauthentication rule and decision log |
| Shared work | Mouse-handover protocol, touchpad control scenario and model comparison |

## First milestones

- [ ] Load Balabit, visualize one session and verify identifiers against public labels.
- [ ] Train the baseline and produce an initial error table on held-out sessions.
- [ ] Build a test page and record an ordinary session and a mouse-handover session. Store the handover annotation separately from model inputs.

The first demonstration should replay a recorded session and show the actual user-change time, model scores and reauthentication decision on a common timeline.
