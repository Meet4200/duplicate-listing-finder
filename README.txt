DUPLICATE LISTING FINDER: DATA

listings.csv contains 500 product listings from different sellers on an
online marketplace, one per row.

Columns
  id         Listing number, for example L-001
  seller     Seller name
  brand      Brand as entered by the seller
  category   Category as entered by the seller
  title      Listing title as typed by the seller
  details    Extra details entered by the seller (can be empty)
  price      Price in rupees

The file is UTF-8 and uses standard CSV quoting.

Output
Produce a file named groups.csv with one row per listing and these columns:
  id, group_id
Listings of the same product share a group_id. A listing with no duplicate
gets a group_id of its own.
