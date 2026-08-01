# Start the demo (phone + laptop)

For the app already installed on a phone. Setting up from scratch — toolchain, backend, building
and installing the APK — is [INSTALL.md](INSTALL.md).

Phone and laptop must be on the **same Wi-Fi**. Mobile data will not work — the backend lives on a
private `10.x` address that only exists on the local network.

## 1. Start the backend

In its own terminal, and leave it running:

```bash
cd ~/Documents/Biometric_Payment/backend
../.venv/bin/uvicorn app.main:app --host 0.0.0.0 --port 8000
```

`--host 0.0.0.0` is the part that matters: the default would only accept connections from the
laptop itself, and the phone would never get in.

You should see `Uvicorn running on http://0.0.0.0:8000`. Leave this terminal open; Ctrl-C stops it.

## 2. Find the laptop's address

In a second terminal:

```bash
hostname -I
```

Prints something like `192.168.1.42`. That is the number the phone needs.

**Not** the number a "what is my IP" website shows — that is your router's public address and it
cannot reach the laptop.

## 3. Point the app at it

On the phone, open **Biometric Payment**:

1. On the sign-in screen tap **Server**
2. Type just the address from step 2 — e.g. `192.168.1.42` (port and path are filled in for you)
3. Tap **Test** → expect *Connected — recogniser: demo*
4. Tap **Save**

Only needed the first time, or after joining a different Wi-Fi. The address is remembered.

## 4. Sign in

| Role | Email | Password |
|---|---|---|
| Seller (the till) | `bob@shop.example.com` | `sellerpass123` |
| Customer | `alice@example.com` | `customerpass123` |

Alice is already palm-enrolled with a test card, so a payment works immediately.

## 5. Take a payment

Signed in as **Bob**: *Palm payment* → key an amount → *Scan palmprint* → *Charge*.

The customer is identified from the scan, so **Alice** is charged even though Bob is the one
logged in. Check either account's history and the same transaction appears — as a sale for Bob, as
a purchase for Alice.

To enrol someone new: sign in as them, *Register my palmprint*, then *Add card*. With the fake
recogniser the identity comes from **image brightness**, so enrol and pay under similar lighting or
the scan will land on a different identity and come back `NO_MATCH`.

---

## When it will not connect

Work down the list:

1. **Is the backend still running?** Check the terminal from step 1.
2. **Has the IP changed?** Re-run `hostname -I`. It changes with every new Wi-Fi network. Update it
   under **Server**.
3. **Is the phone on Wi-Fi, not mobile data?**
4. **Confirm from the phone's browser:** open `http://<ip>:8000/health`. JSON means the network is
   fine and the problem is in the app; nothing means the network is blocking it.
5. **Some public/guest Wi-Fi blocks device-to-device traffic** and no address will work. Fall back
   to USB: build the app against `localhost` (`--dart-define=API_BASE_URL=http://localhost:8000/api/v1`,
   or just set it under **Server**), plug the phone in, and run `adb reverse tcp:8000 tcp:8000`.
   That tunnels over the cable and ignores Wi-Fi entirely — but re-run it after every replug.
   Full steps: [INSTALL.md §6](INSTALL.md#6-connect-the-phone-to-the-backend).

## Emulator instead of a phone

```bash
cd ~/Documents/Biometric_Payment && ./run-demo.sh
```

Starts the backend, boots the AVD, sets up the tunnel and launches the app. See README for the
two things this laptop gets wrong (`10.0.2.2` routing, and RAM during builds).
